#!/usr/bin/env python3
"""
Optimized YouTube Scraper for Apify
Production-ready version with comprehensive error handling, monitoring, and data validation
FIXED VERSION: Compatible with older Apify client versions
"""

import os
import json
import asyncio
import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TypedDict
from datetime import datetime, timezone
from collections import defaultdict
from urllib.parse import urlparse
from dataclasses import dataclass, field
from enum import Enum

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import load_dotenv
from apify_client import ApifyClientAsync

# ──────────────────────────────────────────────────────────────────────────────
# Configuration & Types
# ──────────────────────────────────────────────────────────────────────────────

class QueryType(Enum):
    DISCOVERY = "discovery"
    PATTERNS = "patterns"
    DEMOGRAPHICS = "demographics"

class VideoItem(TypedDict, total=False):
    """Schema for video items returned from Apify"""
    url: str
    id: str
    videoId: str
    title: str
    description: str
    viewCount: int
    likeCount: int
    dislikeCount: int
    channelName: str
    channelId: str
    publishedAt: str
    duration: str
    thumbnail: str
    tags: List[str]

@dataclass
class ScraperConfig:
    """Configuration for the scraper"""
    country: str
    actor_id: str = "1p1aa7gcSydPkAE0d"
    concurrency: int = 8
    query_chunk_size: int = 35
    max_retries: int = 3
    retry_backoff: float = 2.0
    timeout_secs: int = 2400
    page_size: int = 1000
    rate_limit_per_minute: int = 60
    enable_streaming: bool = False
    enable_monitoring: bool = True
    save_failed_batches: bool = True
    
    # MaxResults overrides per query type
    max_results: Dict[str, int] = field(default_factory=lambda: {
        "discovery": 15,
        "patterns": 15,
        "demographics": 15
    })
    
    def __post_init__(self):
        self.country_upper = self.country.upper()
        self.country_lower = self.country.lower()
        
        # Override from environment if available
        self.concurrency = int(os.getenv("APIFY_CONCURRENCY", str(self.concurrency)))
        self.query_chunk_size = int(os.getenv("APIFY_QUERY_CHUNK_SIZE", str(self.query_chunk_size)))
        self.max_results["discovery"] = int(os.getenv("APIFY_MAXRESULTS_DISCOVERY", str(self.max_results["discovery"])))
        self.max_results["patterns"] = int(os.getenv("APIFY_MAXRESULTS_PATTERNS", str(self.max_results["patterns"])))
        self.max_results["demographics"] = int(os.getenv("APIFY_MAXRESULTS_DEMOGRAPHICS", str(self.max_results["demographics"])))

# ──────────────────────────────────────────────────────────────────────────────
# Monitoring & Metrics
# ──────────────────────────────────────────────────────────────────────────────

class MetricsCollector:
    """Collect and track metrics for monitoring"""
    
    def __init__(self):
        self.start_time = datetime.now()
        self.counters = defaultdict(int)
        self.timings = defaultdict(list)
        self.errors = []
    
    def increment(self, metric: str, value: int = 1):
        self.counters[metric] += value
    
    def record_timing(self, operation: str, duration_seconds: float):
        self.timings[operation].append(duration_seconds)
    
    def record_error(self, error: str, context: Dict[str, Any]):
        self.errors.append({
            "timestamp": datetime.now().isoformat(),
            "error": error,
            "context": context
        })
    
    def get_summary(self) -> Dict[str, Any]:
        duration = (datetime.now() - self.start_time).total_seconds()
        
        summary = {
            "duration_seconds": duration,
            "start_time": self.start_time.isoformat(),
            "end_time": datetime.now().isoformat(),
            "counters": dict(self.counters),
            "timings": {
                op: {
                    "count": len(times),
                    "mean": sum(times) / len(times) if times else 0,
                    "min": min(times) if times else 0,
                    "max": max(times) if times else 0
                }
                for op, times in self.timings.items()
            },
            "errors": self.errors,
            "error_count": len(self.errors),
            "success_rate": self.counters.get("runs.succeeded", 0) / max(self.counters.get("runs.total", 1), 1)
        }
        
        if duration > 0:
            summary["requests_per_second"] = self.counters.get("requests", 0) / duration
        
        return summary
    
    async def push_to_monitoring(self, service: str = "datadog"):
        """Push metrics to external monitoring service"""
        # Implementation would depend on the monitoring service
        # Example: DataDog, CloudWatch, Prometheus, etc.
        summary = self.get_summary()
        logging.info(f"Would push metrics to {service}: {summary['counters']}")
        return summary

# ──────────────────────────────────────────────────────────────────────────────
# Rate Limiting
# ──────────────────────────────────────────────────────────────────────────────

class RateLimiter:
    """Async rate limiter for API calls"""
    
    def __init__(self, max_per_minute: int = 60):
        self.max_per_minute = max_per_minute
        self.requests = []
        self.lock = asyncio.Lock()
    
    async def acquire(self):
        async with self.lock:
            now = datetime.now()
            # Remove requests older than 1 minute
            self.requests = [r for r in self.requests if (now - r).total_seconds() < 60]
            
            if len(self.requests) >= self.max_per_minute:
                oldest = self.requests[0]
                sleep_time = 60 - (now - oldest).total_seconds()
                if sleep_time > 0:
                    logging.info(f"Rate limit reached, sleeping for {sleep_time:.1f}s")
                    await asyncio.sleep(sleep_time)
                    # Recalculate after sleep
                    now = datetime.now()
                    self.requests = [r for r in self.requests if (now - r).total_seconds() < 60]
            
            self.requests.append(now)

# ──────────────────────────────────────────────────────────────────────────────
# Streaming Writer for Large Datasets
# ──────────────────────────────────────────────────────────────────────────────

class StreamingWriter:
    """Stream data to Parquet files for memory efficiency"""
    
    def __init__(self, path: Path):
        self.path = path
        self.writer = None
        self.schema = None
        self.row_count = 0
        
    def write_batch(self, rows: List[Dict[str, Any]]):
        if not rows:
            return
            
        # Convert to PyArrow table
        table = pa.Table.from_pylist(rows)
        
        if self.writer is None:
            self.schema = table.schema
            self.writer = pq.ParquetWriter(self.path, self.schema, compression='snappy')
        
        self.writer.write_table(table)
        self.row_count += len(rows)
        
    def close(self):
        if self.writer:
            self.writer.close()
            logging.info(f"Closed parquet writer: {self.path}, wrote {self.row_count} rows")

# ──────────────────────────────────────────────────────────────────────────────
# Data Validation & Processing
# ──────────────────────────────────────────────────────────────────────────────

class DataValidator:
    """Validate and clean scraped data"""
    
    @staticmethod
    def validate_url(url: str) -> bool:
        """Validate URL format"""
        try:
            result = urlparse(url)
            return all([
                result.scheme in ('http', 'https'),
                result.netloc,
                'youtube.com' in result.netloc or 'youtu.be' in result.netloc
            ])
        except Exception:
            return False
    
    @staticmethod
    def validate_item(item: Dict[str, Any]) -> bool:
        """Validate minimum required fields in item"""
        # Must have at least one identifier
        has_identifier = any(k in item for k in ['url', 'id', 'videoId'])
        
        # Should have some content
        has_content = any(k in item for k in ['title', 'description'])
        
        return has_identifier and has_content
    
    @staticmethod
    def coerce_url(item: Dict[str, Any]) -> Optional[str]:
        """Extract or construct valid URL from item"""
        # Try direct URL first
        if "url" in item:
            url = item["url"]
            if isinstance(url, str) and DataValidator.validate_url(url):
                return url
        
        # Try to construct from video ID
        vid = item.get("id") or item.get("videoId")
        if isinstance(vid, str) and vid:
            constructed_url = f"https://www.youtube.com/watch?v={vid}"
            if DataValidator.validate_url(constructed_url):
                return constructed_url
        
        return None
    
    @staticmethod
    def clean_item(item: Dict[str, Any]) -> Dict[str, Any]:
        """Clean and normalize item data"""
        cleaned = item.copy()
        
        # Ensure numeric fields are actually numeric
        for field in ['viewCount', 'likeCount', 'dislikeCount']:
            if field in cleaned and cleaned[field] is not None:
                try:
                    cleaned[field] = int(cleaned[field])
                except (ValueError, TypeError):
                    cleaned[field] = None
        
        # Clean strings
        for field in ['title', 'description', 'channelName']:
            if field in cleaned and isinstance(cleaned[field], str):
                cleaned[field] = cleaned[field].strip()
        
        # Parse dates
        if 'publishedAt' in cleaned and cleaned['publishedAt']:
            try:
                # Ensure ISO format
                dt = datetime.fromisoformat(cleaned['publishedAt'].replace('Z', '+00:00'))
                cleaned['publishedAt'] = dt.isoformat()
            except (ValueError, TypeError):
                pass
        
        return cleaned

# ──────────────────────────────────────────────────────────────────────────────
# YouTube Scraper Core
# ──────────────────────────────────────────────────────────────────────────────

class YouTubeScraper:
    """Main scraper class with all optimizations"""
    
    def __init__(self, config: ScraperConfig, apify_token: str):
        self.config = config
        self.apify_token = apify_token
        self.logger = logging.getLogger(self.__class__.__name__)
        self.metrics = MetricsCollector()
        self.rate_limiter = RateLimiter(config.rate_limit_per_minute)
        self.validator = DataValidator()
        
        # Setup paths
        self.export_dir = Path("outputs/exports")
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.excel_path = self.export_dir / f"{config.country_upper}_youtube_scrape.xlsx"
        self.parquet_dir = self.export_dir / "parquet"
        self.parquet_dir.mkdir(parents=True, exist_ok=True)
        
        # Allowed input paths for security
        self.allowed_input_roots = {
            (Path("outputs") / "apify_inputs" / "countries").resolve(),
            (Path("outputs") / "apify_inputs").resolve(),
        }
        
        # Streaming writers if enabled
        self.streaming_writers = {} if config.enable_streaming else None
        
    def _ensure_allowed_path(self, path: Path) -> Path:
        """Ensure path is within allowed directories"""
        resolved = path.resolve()
        if not any(str(resolved).startswith(str(root)) for root in self.allowed_input_roots):
            raise RuntimeError(f"Path outside allowed roots: {resolved}")
        return resolved
    
    def _safe_load_json(self, path: Path) -> Dict[str, Any]:
        """Safely load JSON file with path validation"""
        safe_path = self._ensure_allowed_path(path)
        with safe_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    
    def _normalize_query_type(self, filename: str) -> str:
        """Normalize query type from filename"""
        name = filename.lower()
        if "discovery" in name:
            return QueryType.DISCOVERY.value
        if "pattern" in name:
            return QueryType.PATTERNS.value
        if "demographic" in name:
            return QueryType.DEMOGRAPHICS.value
        raise ValueError(f"Unknown query file: {filename}")
    
    def _dedupe_queries(self, raw_queries: List[Any]) -> List[str]:
        """Deduplicate and clean queries"""
        queries = []
        seen = set()
        
        for q in raw_queries or []:
            if not isinstance(q, str):
                continue
            cleaned = q.strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            if key not in seen:
                seen.add(key)
                queries.append(cleaned)
        
        return queries
    
    def _calculate_optimal_batch_size(self, queries: List[str]) -> int:
        """Calculate optimal batch size based on query complexity"""
        if not queries:
            return self.config.query_chunk_size
        
        avg_length = sum(len(q) for q in queries) / len(queries)
        
        if avg_length < 20:
            return min(50, len(queries))  # Short queries
        elif avg_length < 50:
            return min(35, len(queries))  # Medium queries
        else:
            return min(20, len(queries))  # Long queries
    
    def _chunk_queries(self, queries: List[str]) -> List[List[str]]:
        """Chunk queries with optimal sizing"""
        batch_size = self._calculate_optimal_batch_size(queries)
        self.logger.info(f"Using batch size: {batch_size} for {len(queries)} queries")
        return [queries[i:i+batch_size] for i in range(0, len(queries), batch_size)]
    
    def _build_actor_input(self, query_type: str, queries: List[str]) -> Dict[str, Any]:
        per_query_cap = self.config.max_results[query_type]
        return {
            "keywords": queries,
            "maxResults": per_query_cap,               # per-query cap
            "maxItems": len(queries) * per_query_cap,  # batch hard ceiling
            "searchType": "video",
            "includeShorts": False,
            "limitToChannels": [],
            "proxyConfiguration": {"useApifyProxy": True},
        }



    # def _build_actor_input(self, query_type: str, queries: List[str]) -> Dict[str, Any]:
    #     """Build input for Apify actor"""
    #     return {
    #         "keywords": queries,
    #         "maxResults": self.config.max_results[query_type],
    #         "searchType": "video",
    #         "includeShorts": False,
    #         "limitToChannels": [],
    #         "proxyConfiguration": {"useApifyProxy": True},
    #     }
    
    async def _run_one_batch_with_retry(
        self,
        client: ApifyClientAsync,
        run_input: Dict[str, Any],
        meta: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Run one batch with retry logic and rate limiting"""
        
        await self.rate_limiter.acquire()
        
        actor = client.actor(self.config.actor_id)
        start_time = datetime.now()
        
        for attempt in range(1, self.config.max_retries + 1):
            try:
                self.logger.info(f"Running batch (attempt {attempt}/{self.config.max_retries}): {meta}")
                
                run = await actor.call(
                    run_input=run_input,
                    timeout_secs=self.config.timeout_secs,
                    memory_mbytes=1024
                )
                
                if not run:
                    raise RuntimeError("Actor returned None")
                
                duration = (datetime.now() - start_time).total_seconds()
                self.metrics.record_timing("batch_run", duration)
                self.metrics.increment("runs.succeeded")
                
                return {
                    "status": "SUCCEEDED",
                    "dataset_id": run.get("defaultDatasetId"),
                    "run_id": run.get("id"),
                    "attempts": attempt,
                    "duration_seconds": duration,
                    **meta,
                }
                
            except Exception as e:
                self.metrics.increment("run.retries")
                
                if attempt == self.config.max_retries:
                    self.logger.error(f"Batch FAILED after {attempt} attempts: {meta}, Error: {e}")
                    self.metrics.increment("runs.failed")
                    self.metrics.record_error(str(e), meta)
                    return {
                        "status": "FAILED",
                        "error": str(e),
                        "attempts": attempt,
                        **meta
                    }
                
                sleep_time = self.config.retry_backoff ** (attempt - 1)
                self.logger.warning(f"Batch retry {attempt}/{self.config.max_retries} in {sleep_time:.1f}s: {meta}")
                await asyncio.sleep(sleep_time)
    
    async def _fetch_dataset_items_optimized(
        self,
        client: ApifyClientAsync,
        dataset_id: str
    ) -> List[Dict[str, Any]]:
        """Fetch dataset items with concurrent pagination"""
        
        ds = client.dataset(dataset_id)
        
        # Get total count
        first = await ds.list_items(limit=1, offset=0)
        total = first.total or 0
        
        if total <= 1:
            return first.items or []
        
        # Create concurrent fetch tasks
        tasks = [
            ds.list_items(limit=self.config.page_size, offset=offset)
            for offset in range(0, total, self.config.page_size)
        ]
        
        pages = await asyncio.gather(*tasks, return_exceptions=True)
        
        items = []
        for page in pages:
            if isinstance(page, Exception):
                self.logger.error(f"Pagination failed: {page}")
                continue
            items.extend(page.items or [])
        
        return items
    
    def _flatten_items(
        self,
        items: List[Dict[str, Any]],
        scope: str,
        country: str,
        variant: str,
        query_type: str,
        query_batch_id: int,
        source_file: str,
        passed_queries: List[str]
    ) -> List[Dict[str, Any]]:
        """Process and flatten items with validation"""
        
        output = []
        batch_preview = ", ".join(passed_queries[:5]) + (" ..." if len(passed_queries) > 5 else "")
        collected_at = datetime.now(timezone.utc).isoformat()
        
        for item in items or []:
            # Validate item
            if not self.validator.validate_item(item):
                self.logger.warning(f"Skipping invalid item: {item.get('id', 'unknown')}")
                self.metrics.increment("items.invalid")
                continue
            
            # Clean item
            cleaned_item = self.validator.clean_item(item)
            
            # Get or construct URL
            url = self.validator.coerce_url(cleaned_item)
            if not url:
                self.logger.warning(f"Skipping item without valid URL: {cleaned_item.get('id', 'unknown')}")
                self.metrics.increment("items.no_url")
                continue
            
            # Build row with metadata
            row = {
                "scope": scope,
                "country": country,
                "variant": variant or None,
                "query_type": query_type,
                "query_batch_id": query_batch_id,
                "source_file": source_file.replace("\\", "/"),
                "queries_in_batch": batch_preview,
                "url": url,
                "lineage.run_collected_at": collected_at,
                "lineage.scraper_version": "2.0.0",
            }
            
            # Merge with cleaned item
            row.update(cleaned_item)
            output.append(row)
            self.metrics.increment("items.processed")
        
        return output
    
    def _dedupe_dataframe_with_tracking(
        self,
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Deduplicate DataFrame and track duplicates"""
        
        if df.empty:
            return df, pd.DataFrame()
        
        key = "url" if "url" in df.columns else "id" if "id" in df.columns else None
        if not key:
            return df, pd.DataFrame()
        
        # Mark duplicates
        df['is_duplicate'] = df.duplicated(subset=[key], keep='first')
        duplicates_df = df[df['is_duplicate']].copy()
        unique_df = df[~df['is_duplicate']].drop(columns=['is_duplicate'])
        
        if len(duplicates_df) > 0:
            self.logger.info(f"Removed {len(duplicates_df)} duplicates on key '{key}'")
            self.metrics.increment("duplicates.removed", len(duplicates_df))
        
        return unique_df.reset_index(drop=True), duplicates_df
    
    def _save_failed_batches(self, run_log: List[Dict[str, Any]]):
        """Save failed batches for retry in subsequent runs"""
        
        failed = [r for r in run_log if r.get("status") == "FAILED"]
        
        if not failed:
            return
        
        retry_file = self.export_dir / f"{self.config.country_upper}_failed_batches.json"
        
        with open(retry_file, "w") as f:
            json.dump(failed, f, indent=2, default=str)
        
        self.logger.info(f"Saved {len(failed)} failed batches to {retry_file}")
    
    def _load_retry_batches(self) -> List[Dict[str, Any]]:
        """Load previously failed batches for retry"""
        
        retry_file = self.export_dir / f"{self.config.country_upper}_failed_batches.json"
        
        if not retry_file.exists():
            return []
        
        with open(retry_file) as f:
            batches = json.load(f)
        
        self.logger.info(f"Loaded {len(batches)} failed batches for retry")
        return batches
    
    def _discover_configs(self) -> List[Tuple[Path, str, str, str]]:
        """Discover configuration files for the country"""
        
        configs = []
        
        # Country-level configs
        base = Path("outputs") / "apify_inputs" / "countries" / self.config.country_lower
        if base.exists():
            for fname in ("01_discovery.json", "02_patterns.json", "03_demographics.json"):
                path = base / fname
                if path.exists():
                    configs.append((path, "country", self.config.country_upper, ""))
        
        # Variant-level configs
        base = Path("outputs") / "apify_inputs" / self.config.country_upper
        if base.exists():
            for variant_dir in sorted([p for p in base.iterdir() if p.is_dir()]):
                for fname in ("01_discovery.json", "02_patterns.json", "03_demographics.json"):
                    path = variant_dir / fname
                    if path.exists():
                        configs.append((path, "variant", self.config.country_upper, variant_dir.name))
        
        return configs
    
    async def run(self) -> Dict[str, Any]:
        """Main execution method - FIXED VERSION"""
        
        self.logger.info(f"Starting scraper for {self.config.country_upper}")
        self.metrics.increment("runs.total")
        
        # FIX: Use client without async context manager for compatibility
        client = ApifyClientAsync(
            token=self.apify_token,
            max_retries=8,
            min_delay_between_retries_millis=500,
            timeout_secs=360,
        )
        
        try:
            # Discover configuration files
            specs = self._discover_configs()
            
            if not specs:
                raise RuntimeError(f"No configurations found for {self.config.country_upper}")
            
            self.logger.info(f"Found {len(specs)} configuration files")
            
            # Setup concurrency control
            semaphore = asyncio.Semaphore(self.config.concurrency)
            
            async def guard(coro):
                async with semaphore:
                    return await coro
            
            # Initialize data storage
            if self.config.enable_streaming:
                self.streaming_writers = {
                    QueryType.DISCOVERY.value: StreamingWriter(
                        self.parquet_dir / f"{self.config.country_upper}_discovery.parquet"
                    ),
                    QueryType.PATTERNS.value: StreamingWriter(
                        self.parquet_dir / f"{self.config.country_upper}_patterns.parquet"
                    ),
                    QueryType.DEMOGRAPHICS.value: StreamingWriter(
                        self.parquet_dir / f"{self.config.country_upper}_demographics.parquet"
                    ),
                }
            else:
                rows = {
                    QueryType.DISCOVERY.value: [],
                    QueryType.PATTERNS.value: [],
                    QueryType.DEMOGRAPHICS.value: [],
                }
            
            run_log = []
            duplicates_tracker = []
            
            # Check for retry batches
            retry_batches = self._load_retry_batches() if self.config.save_failed_batches else []
            
            # Schedule all runs
            run_tasks = []
            meta_for_runs = []
            
            for (json_path, scope, country, variant) in specs:
                query_type = self._normalize_query_type(json_path.name)
                config = self._safe_load_json(json_path)
                
                all_queries = self._dedupe_queries(config.get("searchQueries", []))
                
                if not all_queries:
                    self.logger.warning(f"No queries in {json_path}")
                    run_log.append({
                        "status": "FAILED",
                        "error": f"No queries in {json_path}",
                        "scope": scope,
                        "country": country,
                        "variant": variant,
                        "query_type": query_type,
                    })
                    continue
                
                # Chunk queries with optimal sizing
                chunked_queries = self._chunk_queries(all_queries)
                
                for batch_id, queries in enumerate(chunked_queries, start=1):
                    run_input = self._build_actor_input(query_type, queries)
                    
                    meta = {
                        "scope": scope,
                        "country": country,
                        "variant": variant,
                        "query_type": query_type,
                        "query_batch_id": batch_id,
                        "source_file": str(json_path),
                        "query_count": len(queries),
                    }
                    
                    meta_for_runs.append(meta)
                    run_tasks.append(
                        guard(self._run_one_batch_with_retry(client, run_input, meta))
                    )
            
            # Execute all runs
            run_results = await asyncio.gather(*run_tasks, return_exceptions=True)
            
            # Process results
            fetch_tasks = []
            resolved_meta = []
            
            for result in run_results:
                if isinstance(result, Exception):
                    self.logger.error(f"Run exception: {result}")
                    run_log.append({"status": "FAILED", "error": str(result)})
                    continue
                
                resolved_meta.append(result)
                run_log.append(result)
                
                if result.get("status") == "SUCCEEDED" and result.get("dataset_id"):
                    fetch_tasks.append(
                        asyncio.create_task(
                            self._fetch_dataset_items_optimized(client, result["dataset_id"])
                        )
                    )
                else:
                    fetch_tasks.append(asyncio.create_task(asyncio.sleep(0, result=[])))
            
            # Fetch all datasets
            fetched = await asyncio.gather(*fetch_tasks)
            
            # Process fetched items
            fetch_index = 0
            for meta in resolved_meta:
                if meta.get("status") != "SUCCEEDED":
                    continue
                
                items = fetched[fetch_index]
                fetch_index += 1
                
                # Re-read config for exact batch queries
                config = self._safe_load_json(Path(meta["source_file"]))
                all_queries = self._dedupe_queries(config.get("searchQueries", []))
                
                # Calculate actual batch
                batch_size = self._calculate_optimal_batch_size(all_queries)
                start = (meta["query_batch_id"] - 1) * batch_size
                end = start + batch_size
                batch_queries = all_queries[start:end]
                
                # Flatten and validate items
                flattened = self._flatten_items(
                    items,
                    scope=meta["scope"],
                    country=meta["country"],
                    variant=meta.get("variant", ""),
                    query_type=meta["query_type"],
                    query_batch_id=meta["query_batch_id"],
                    source_file=meta["source_file"],
                    passed_queries=batch_queries,
                )
                
                # Store results
                if self.config.enable_streaming:
                    writer = self.streaming_writers[meta["query_type"]]
                    writer.write_batch(flattened)
                else:
                    rows[meta["query_type"]].extend(flattened)
            
            # Close streaming writers if used
            if self.config.enable_streaming:
                for writer in self.streaming_writers.values():
                    writer.close()
                
                # Load back for Excel export
                rows = {}
                for query_type in [QueryType.DISCOVERY, QueryType.PATTERNS, QueryType.DEMOGRAPHICS]:
                    parquet_file = self.parquet_dir / f"{self.config.country_upper}_{query_type.value}.parquet"
                    if parquet_file.exists():
                        rows[query_type.value] = pd.read_parquet(parquet_file).to_dict('records')
                    else:
                        rows[query_type.value] = []
            
            # Create DataFrames
            def df_from_rows(data: List[Dict[str, Any]]) -> pd.DataFrame:
                return pd.json_normalize(data, sep=".") if data else pd.DataFrame()
            
            df_discovery = df_from_rows(rows[QueryType.DISCOVERY.value])
            df_patterns = df_from_rows(rows[QueryType.PATTERNS.value])
            df_demographics = df_from_rows(rows[QueryType.DEMOGRAPHICS.value])
            
            # Deduplicate with tracking
            df_discovery, dup_discovery = self._dedupe_dataframe_with_tracking(df_discovery)
            df_patterns, dup_patterns = self._dedupe_dataframe_with_tracking(df_patterns)
            df_demographics, dup_demographics = self._dedupe_dataframe_with_tracking(df_demographics)
            
            # Track all duplicates
            duplicates_tracker.extend(dup_discovery.to_dict('records'))
            duplicates_tracker.extend(dup_patterns.to_dict('records'))
            duplicates_tracker.extend(dup_demographics.to_dict('records'))
            
            # Create summary metrics
            metrics_summary = self.metrics.get_summary()
            metrics_summary.update({
                "discovery_rows": len(df_discovery),
                "patterns_rows": len(df_patterns),
                "demographics_rows": len(df_demographics),
                "total_duplicates": len(duplicates_tracker),
                "country": self.config.country_upper,
            })
            
            # Save failed batches for retry
            if self.config.save_failed_batches:
                self._save_failed_batches(run_log)
            
            # Write Excel output
            with pd.ExcelWriter(self.excel_path, engine="openpyxl") as writer:
                def write_sheet(df: pd.DataFrame, name: str):
                    meta_cols = [
                        "scope", "country", "variant", "query_type",
                        "query_batch_id", "source_file", "queries_in_batch", "url"
                    ]
                    
                    if df.empty:
                        pd.DataFrame(columns=meta_cols).to_excel(
                            writer, sheet_name=name, index=False
                        )
                        return
                    
                    # Order columns
                    cols = [c for c in meta_cols if c in df.columns]
                    cols += [c for c in df.columns if c not in meta_cols]
                #    df[cols].to_excel(writer, sheet_name=name, index=False)
                    df[cols].replace(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', regex=True).to_excel(writer, sheet_name=name, index=False)
                
                # Write data sheets
                write_sheet(df_discovery, "Discovery")
                write_sheet(df_patterns, "Patterns")
                write_sheet(df_demographics, "Demographics")
                
                # Write run log
                if run_log:
                    pd.DataFrame(run_log).to_excel(writer, sheet_name="RunLog", index=False)
                
                # Write metrics
                metrics_df = pd.DataFrame([
                    {"metric": k, "value": v}
                    for k, v in metrics_summary.items()
                    if not isinstance(v, (dict, list))
                ])
                if not metrics_df.empty:
                    metrics_df.to_excel(writer, sheet_name="Metrics", index=False)
                
                # Write duplicates tracker
                if duplicates_tracker:
                    pd.DataFrame(duplicates_tracker).to_excel(
                        writer, sheet_name="Duplicates", index=False
                    )
            
            self.logger.info(f"✅ Scraping complete. Excel written to: {self.excel_path}")
            
            # Push metrics if enabled
            if self.config.enable_monitoring:
                await self.metrics.push_to_monitoring()
            
            return metrics_summary
            
        # finally:
        #     # FIX: Manual cleanup for older Apify client version
        #     await client._http_session.close()


        finally:
            try:
                # Prefer official close() if present (newer clients)
                if hasattr(client, "close") and callable(client.close):
                    maybe_coro = client.close()
                    if asyncio.iscoroutine(maybe_coro):
                        await maybe_coro
                # Fallback for older clients with an aiohttp session
                elif hasattr(client, "_http_session"):
                    await client._http_session.close()
            except Exception as e:
                self.logger.debug(f"Client close skipped: {e}")
# ──────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ──────────────────────────────────────────────────────────────────────────────

def setup_logging(verbose: bool = False):
    """Configure logging"""
    level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Reduce noise from third-party libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("apify_client").setLevel(logging.WARNING)

def load_environment() -> str:
    """Load environment and get API token"""
    repo_root = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parents[1].exists() else Path.cwd()
    env_path = repo_root / ".env"
    
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
    
    apify_token = os.getenv("APIFY_TOKEN")
    if not apify_token:
        raise RuntimeError(f"APIFY_TOKEN not set. Looked for .env at: {env_path}")
    
    return apify_token

async def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Optimized YouTube scraper using Apify",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "country",
        help="Country name (e.g., Algeria, Egypt, Morocco)"
    )
    
    parser.add_argument(
        "--actor-id",
        default="1p1aa7gcSydPkAE0d",
        help="Apify actor ID"
    )
    
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Number of concurrent runs"
    )
    
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=35,
        help="Number of queries per batch"
    )
    
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum retry attempts per batch"
    )
    
    parser.add_argument(
        "--enable-streaming",
        action="store_true",
        help="Enable streaming to Parquet for large datasets"
    )
    
    parser.add_argument(
        "--disable-monitoring",
        action="store_true",
        help="Disable metrics monitoring"
    )
    
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger("main")
    
    try:
        # Load environment
        apify_token = load_environment()
        
        # Create config
        config = ScraperConfig(
            country=args.country,
            actor_id=args.actor_id,
            concurrency=args.concurrency,
            query_chunk_size=args.chunk_size,
            max_retries=args.max_retries,
            enable_streaming=args.enable_streaming,
            enable_monitoring=not args.disable_monitoring,
        )
        
        # Run scraper
        scraper = YouTubeScraper(config, apify_token)
        metrics = await scraper.run()
        
        # Log final metrics
        logger.info(f"Final metrics: {json.dumps(metrics, indent=2, default=str)}")
        
    except Exception as e:
        logger.error(f"Scraper failed: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    asyncio.run(main())