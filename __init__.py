"""
conformal_marketing
===================
Conformal prediction for marketing / customer analytics.

Modules
-------
data_loader         : load Online Retail II or generate synthetic replica
feature_engineering : RFM features, segmentation, overlapping groups
models              : XGBoost wrappers for churn + CLV prediction
conformal           : MarginalConformal, MondrianConformal, ConditionalCalibration
evaluation          : coverage tables, diagnostic plots
"""

from .data_loader         import load_data, generate_synthetic_retail
from .feature_engineering import build_customer_dataset, summarise_dataset
from .models              import MarketingClassifier, MarketingRegressor
from .conformal           import (
    MarginalConformal,
    MondrianConformal,
    ConditionalCalibration,
    run_all_methods,
    ConformalResult,
)
from .evaluation import (
    coverage_table,
    conditional_coverage_gap_table,
    plot_coverage_by_group,
    plot_set_sizes,
    plot_threshold_distribution,
    plot_coverage_gap_by_group,
    plot_coverage_vs_alpha,
    print_summary,
)

__all__ = [
    "load_data", "generate_synthetic_retail",
    "build_customer_dataset", "summarise_dataset",
    "MarketingClassifier", "MarketingRegressor",
    "MarginalConformal", "MondrianConformal", "ConditionalCalibration",
    "run_all_methods", "ConformalResult",
    "coverage_table", "conditional_coverage_gap_table",
    "plot_coverage_by_group", "plot_set_sizes",
    "plot_threshold_distribution", "plot_coverage_gap_by_group",
    "plot_coverage_vs_alpha", "print_summary",
]
