"""
MarketLens - Analyse customer reviews using data cleaning, sentiment classification, and topic clustering.

Modular architecture for customer feedback ingestion, data cleaning,
exploratory data analysis, and advanced marketing analytics.
"""

from __future__ import annotations

from marketlens.analytics import (
    aggregate_by,
    dataset_overview,
    filter_by_date_range,
    filter_by_language,
    filter_by_product_service,
    filter_by_rating_range,
    filter_by_source,
    filter_by_status,
    filter_dataset,
    product_service_analysis,
    rating_analysis,
    temporal_analysis,
    text_analysis,
)
from marketlens.cleaning import (
    CleaningPipeline,
    detect_duplicates,
    detect_duplicates_by_id,
    get_accepted_data,
    load_cleaned_data,
    load_cleaning_report,
    normalize_rating,
    normalize_text,
    run_pipeline,
    save_cleaned_data,
    save_cleaning_report,
    standardize_date,
)
from marketlens.config import load_settings, settings
from marketlens.exceptions import (
    AmbiguousColumnMappingError,
    DataValidationError,
    FileSizeLimitExceededError,
    InvalidCSVError,
    MarketLensError,
    MissingRequiredColumnsError,
    UnsupportedFileTypeError,
)
from marketlens.ingestion import (
    IngestionRecord,
    IngestionResult,
    ingest,
    load_csv,
)
from marketlens.nlp import (
    MajorityBaselineModel,
    NLPManager,
    TfidfLogisticRegressionSentiment,
    TopicDiscoveryModel,
    prepare_sentiment_dataset,
    rating_to_sentiment,
)

__all__ = [
    "AmbiguousColumnMappingError",
    "CleaningPipeline",
    "DataValidationError",
    "FileSizeLimitExceededError",
    "IngestionRecord",
    "IngestionResult",
    "InvalidCSVError",
    "MajorityBaselineModel",
    "MarketLensError",
    "MissingRequiredColumnsError",
    "NLPManager",
    "OpenAICompatibleProvider",
    "TfidfLogisticRegressionSentiment",
    "TopicDiscoveryModel",
    "UnsupportedFileTypeError",
    "aggregate_by",
    "dataset_overview",
    "detect_duplicates",
    "detect_duplicates_by_id",
    "filter_by_date_range",
    "filter_by_language",
    "filter_by_product_service",
    "filter_by_rating_range",
    "filter_by_source",
    "filter_by_status",
    "filter_dataset",
    "get_accepted_data",
    "ingest",
    "load_cleaned_data",
    "load_cleaning_report",
    "load_csv",
    "load_settings",
    "normalize_rating",
    "normalize_text",
    "prepare_sentiment_dataset",
    "product_service_analysis",
    "rating_analysis",
    "rating_to_sentiment",
    "run_pipeline",
    "save_cleaned_data",
    "save_cleaning_report",
    "settings",
    "standardize_date",
    "temporal_analysis",
    "text_analysis",
]
