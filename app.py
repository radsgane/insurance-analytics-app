"""
Insurance Claim Risk & Customer Analytics System
=================================================
SOLID Principles Applied:
- SRP  : Each class has exactly one job (DataLoader loads, Cleaner cleans, etc.)
- OCP  : New models/evaluators can be added by extending base classes, not editing them

OOP Concepts Applied:
- Abstract Classes & Methods : BaseModel, BaseEvaluator enforce contracts on subclasses
- Inheritance                : LinearModel, LogisticModel inherit from BaseModel
- Polymorphism               : Both models share train/predict interface; caller doesn't care which
- Decorators                 : @handle_exceptions wraps every pipeline step
- Class Methods              : Used in evaluators — no instance state needed
- Access Modifiers           : Private (__) and protected (_) attributes throughout
- Getters & Setters          : test_size validated via @property
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import json
import traceback
from abc import ABC, abstractmethod
from functools import wraps
from io import StringIO

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    precision_recall_fscore_support, confusion_matrix,
    roc_auc_score, roc_curve, classification_report
)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — CUSTOM EXCEPTIONS
# WHY: SRP — exceptions are their own responsibility; user sees clear messages
#      not raw Python tracebacks
# ══════════════════════════════════════════════════════════════════════════════

class AppError(Exception):
    """Base application error. All custom errors inherit from this."""
    def __init__(self, message: str, status_code: int = 500):
        super().__init__(message)
        self.message = message
        self.status_code = status_code

class FileLoadError(AppError):
    """Raised when a file cannot be read or parsed."""
    def __init__(self, detail: str):
        super().__init__(f"File Load Error: {detail}", status_code=400)

class MissingColumnError(AppError):
    """Raised when an expected column is absent from the dataset."""
    def __init__(self, column: str):
        super().__init__(f"Missing Column: '{column}' not found in dataset.", status_code=422)

class DataValidationError(AppError):
    """Raised when data fails a structural validation check."""
    def __init__(self, detail: str):
        super().__init__(f"Data Validation Error: {detail}", status_code=422)

class DataTypeError(AppError):
    """Raised when numeric columns contain non-numeric (string/junk) values."""
    def __init__(self, detail: str):
        super().__init__(f"Data Type Error: {detail}", status_code=422)

class InsufficientDataError(AppError):
    """Raised when too few valid rows remain after cleaning junk data."""
    def __init__(self, detail: str):
        super().__init__(f"Insufficient Data: {detail}", status_code=422)

class ModelError(AppError):
    """Raised when a model is used before training."""
    def __init__(self, detail: str):
        super().__init__(f"Model Error: {detail}", status_code=500)

class PipelineError(AppError):
    """Generic pipeline stage failure."""
    def __init__(self, stage: str, detail: str):
        super().__init__(f"Pipeline failed at '{stage}': {detail}", status_code=500)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — ERROR HANDLING DECORATOR
# WHY: OCP + DRY — wrap any function without modifying its logic; every
#      pipeline step gets identical, consistent error formatting for free
# ══════════════════════════════════════════════════════════════════════════════

def handle_exceptions(func):
    """
    Decorator: catches all errors and returns a standardised dict response.
    WHY: Keeps pipeline functions clean; separates error-handling concern (SRP).
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            result = func(*args, **kwargs)
            return {"status_code": 200, "success": True, "data": result}
        except FileNotFoundError as e:
            return {"status_code": 404, "success": False,
                    "error": "File Not Found",
                    "message": str(e)}
        except FileLoadError as e:
            return {"status_code": e.status_code, "success": False,
                    "error": "File Load Error", "message": e.message}
        except MissingColumnError as e:
            return {"status_code": e.status_code, "success": False,
                    "error": "Missing Column", "message": e.message}
        except DataTypeError as e:
            return {"status_code": e.status_code, "success": False,
                    "error": "Data Type Error", "message": e.message}
        except InsufficientDataError as e:
            return {"status_code": e.status_code, "success": False,
                    "error": "Insufficient Data", "message": e.message}
        except DataValidationError as e:
            return {"status_code": e.status_code, "success": False,
                    "error": "Validation Error", "message": e.message}
        except ModelError as e:
            return {"status_code": e.status_code, "success": False,
                    "error": "Model Error", "message": e.message}
        except PipelineError as e:
            return {"status_code": e.status_code, "success": False,
                    "error": "Pipeline Error", "message": e.message}
        except AppError as e:
            return {"status_code": e.status_code, "success": False,
                    "error": "Application Error", "message": e.message}
        except ValueError as e:
            # Catches format errors like f"₹{value:,.0f}" on a string
            return {"status_code": 422, "success": False,
                    "error": "Value Error",
                    "message": (
                        f"A column expected to contain numbers has text/string values. "
                        f"Please clean your data before proceeding. Detail: {str(e)}"
                    )}
        except Exception as e:
            return {"status_code": 500, "success": False,
                    "error": "Unexpected System Error",
                    "message": f"An unexpected error occurred: {str(e)}. "
                               f"Please check your data and try again.",
                    "trace": traceback.format_exc()}
    return wrapper


def _show_error(response: dict):
    """Renders a formatted error card in Streamlit from a pipeline response dict."""
    code = response.get("status_code", 500)
    err  = response.get("error", "Unknown Error")
    msg  = response.get("message", "No details available.")
    st.error(f"**[{code}] {err}**\n\n{msg}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — DATA SANITIZER (NEW)
# WHY: SRP — dedicated class for detecting and coercing mixed-type columns
#      Handles the case where the first N rows are junk text like "ABC ABC"
#      while the rest are valid numeric data.
# ══════════════════════════════════════════════════════════════════════════════

# Columns that MUST be numeric for the pipeline to work
NUMERIC_COLUMNS = [
    "CustomerAge", "AnnualIncome", "PremiumAmount",
    "PreviousClaims", "ClaimDuration", "HospitalExpense",
    "VehicleAge", "ClaimAmount", "FraudRisk"
]

# FraudRisk must only contain 0 or 1
BINARY_COLUMNS = ["FraudRisk"]

# Minimum rows required after sanitization
MIN_ROWS_REQUIRED = 50


class DataSanitizer:
    """
    Detects and repairs common data quality issues that cause runtime errors:

    1. Numeric columns containing string/junk values (e.g. 'ABC') — coerced to NaN,
       rows with NaN in critical columns are dropped with a clear warning.
    2. FraudRisk column containing values other than 0/1.
    3. Negative values in columns that must be non-negative.
    4. Raises InsufficientDataError if too few valid rows remain.

    SRP : Only responsible for type coercion and structural integrity checks.
    OCP : Add new validation rules without changing existing logic.
    """

    def __init__(self, df: pd.DataFrame):
        self.__df = df.copy()
        self.__warnings: list[str] = []

    def get_dataframe(self) -> pd.DataFrame:
        return self.__df.copy()

    def get_warnings(self) -> list[str]:
        return list(self.__warnings)

    @handle_exceptions
    def sanitize(self) -> dict:
        """
        Run all sanitization checks in order.
        Returns a report dict describing what was fixed/removed.
        """
        original_rows = len(self.__df)
        junk_summary: dict[str, int] = {}

        # ── Step 1: Coerce numeric columns ─────────────────────────────────
        for col in NUMERIC_COLUMNS:
            if col not in self.__df.columns:
                continue  # MissingColumnError raised later in DataLoader

            original_dtype = self.__df[col].dtype

            # If the column is already numeric, skip coercion
            if pd.api.types.is_numeric_dtype(original_dtype):
                continue

            # Count non-numeric values before coercion
            coerced = pd.to_numeric(self.__df[col], errors="coerce")
            junk_count = int(coerced.isna().sum()) - int(self.__df[col].isna().sum())

            if junk_count > 0:
                junk_summary[col] = junk_count
                self.__warnings.append(
                    f"Column '{col}': {junk_count} non-numeric value(s) found and removed."
                )

            self.__df[col] = coerced

        # ── Step 2: Drop rows where ANY critical numeric column is NaN ─────
        critical_cols = [c for c in NUMERIC_COLUMNS if c in self.__df.columns]
        rows_before_drop = len(self.__df)
        self.__df = self.__df.dropna(subset=critical_cols)
        rows_dropped = rows_before_drop - len(self.__df)

        if rows_dropped > 0:
            self.__warnings.append(
                f"{rows_dropped} row(s) removed because they contained "
                f"non-numeric (junk) values in required numeric columns."
            )

        # ── Step 3: Validate FraudRisk is binary (0 or 1) ──────────────────
        if "FraudRisk" in self.__df.columns:
            self.__df["FraudRisk"] = pd.to_numeric(
                self.__df["FraudRisk"], errors="coerce"
            )
            invalid_fraud = ~self.__df["FraudRisk"].isin([0, 1, 0.0, 1.0])
            bad_count = int(invalid_fraud.sum())
            if bad_count > 0:
                self.__df = self.__df[~invalid_fraud]
                self.__warnings.append(
                    f"Column 'FraudRisk': {bad_count} row(s) with values other than "
                    f"0 or 1 were removed."
                )
            self.__df["FraudRisk"] = self.__df["FraudRisk"].astype(int)

        # ── Step 4: Enforce non-negative values ─────────────────────────────
        non_negative_cols = [
            "CustomerAge", "AnnualIncome", "PremiumAmount",
            "PreviousClaims", "ClaimDuration", "HospitalExpense",
            "VehicleAge", "ClaimAmount"
        ]
        for col in non_negative_cols:
            if col not in self.__df.columns:
                continue
            neg_count = int((self.__df[col] < 0).sum())
            if neg_count > 0:
                self.__df = self.__df[self.__df[col] >= 0]
                self.__warnings.append(
                    f"Column '{col}': {neg_count} row(s) with negative values removed."
                )

        # ── Step 5: Ensure enough rows remain ──────────────────────────────
        remaining = len(self.__df)
        if remaining < MIN_ROWS_REQUIRED:
            raise InsufficientDataError(
                f"After removing invalid rows, only {remaining} valid row(s) remain "
                f"(minimum required: {MIN_ROWS_REQUIRED}). "
                f"Please upload a file with more valid data."
            )

        # ── Step 6: Cast all numeric columns to correct types ──────────────
        int_cols = [
            "CustomerAge", "PreviousClaims", "ClaimDuration",
            "VehicleAge", "FraudRisk"
        ]
        float_cols = [
            "AnnualIncome", "PremiumAmount", "HospitalExpense", "ClaimAmount"
        ]
        for col in int_cols:
            if col in self.__df.columns:
                self.__df[col] = self.__df[col].astype(int)
        for col in float_cols:
            if col in self.__df.columns:
                self.__df[col] = self.__df[col].astype(float)

        return {
            "original_rows":  original_rows,
            "valid_rows":     remaining,
            "rows_removed":   original_rows - remaining,
            "junk_by_column": junk_summary,
            "warnings":       self.__warnings,
        }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — DATA LOADER
# WHY: SRP — one class, one job: load and expose raw data
# ══════════════════════════════════════════════════════════════════════════════

REQUIRED_COLUMNS = [
    "CustomerAge", "AnnualIncome", "PolicyType",
    "PremiumAmount", "PreviousClaims", "ClaimDuration",
    "HospitalExpense", "VehicleAge", "ClaimAmount", "FraudRisk"
]

class DataLoader:
    """
    Loads a CSV from an uploaded file object.
    SRP  : Only responsible for reading and basic column validation.
    """

    def __init__(self, file_obj):
        self.__file_obj = file_obj
        self.__df: pd.DataFrame | None = None

    @handle_exceptions
    def load(self) -> pd.DataFrame:
        try:
            df = pd.read_csv(self.__file_obj)
        except Exception as e:
            raise FileLoadError(f"Could not parse CSV: {str(e)}")

        if df.empty:
            raise DataValidationError("The uploaded file is empty.")

        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise MissingColumnError(", ".join(missing))

        self.__df = df
        return df

    def get_dataframe(self) -> pd.DataFrame:
        if self.__df is None:
            raise AppError("Data not loaded yet. Call load() first.")
        return self.__df.copy()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — DATA PROCESSOR (Add Row + Clean)
# WHY: SRP — separate from loading; handles mutation concerns
#      Getter/Setter — test_size validated via property
# ══════════════════════════════════════════════════════════════════════════════

class DataProcessor:
    """
    Handles row addition, cleaning, and train/test splitting.
    OOP  : Private attributes with getter/setter for test_size.
    SRP  : Only responsible for data transformation, not modelling.
    """

    def __init__(self, df: pd.DataFrame):
        self.__df = df.copy()
        self.__test_size = 0.2           # private, validated through property

    # ── Getter / Setter (OOP requirement) ──────────────────────────────────
    @property
    def test_size(self) -> float:
        """Getter — returns current test split fraction."""
        return self.__test_size

    @test_size.setter
    def test_size(self, value: float):
        """Setter — validates before accepting the value."""
        if not isinstance(value, float) or not (0.0 < value < 1.0):
            raise DataValidationError("test_size must be a float strictly between 0 and 1.")
        self.__test_size = value

    # ── Public interface ────────────────────────────────────────────────────
    def get_dataframe(self) -> pd.DataFrame:
        return self.__df.copy()

    @handle_exceptions
    def add_row(self, row: dict) -> pd.DataFrame:
        """Appends one validated row to the working dataframe."""
        missing = [k for k in REQUIRED_COLUMNS if k not in row]
        if missing:
            raise MissingColumnError(", ".join(missing))

        # Type-check each numeric field
        for col in NUMERIC_COLUMNS:
            val = row.get(col)
            if val is not None and not isinstance(val, (int, float, np.integer, np.floating)):
                raise DataTypeError(
                    f"Field '{col}' must be a number, got '{type(val).__name__}' instead."
                )

        if not (0 <= row["FraudRisk"] <= 1):
            raise DataValidationError("FraudRisk must be 0 or 1.")
        if row["CustomerAge"] < 0:
            raise DataValidationError("CustomerAge cannot be negative.")
        if row["ClaimAmount"] < 0:
            raise DataValidationError("ClaimAmount cannot be negative.")

        new_row_df = pd.DataFrame([row])
        self.__df = pd.concat([self.__df, new_row_df], ignore_index=True)
        return self.__df

    @handle_exceptions
    def clean(self) -> dict:
        """
        Removes duplicates and fills missing values.
        Returns cleaning report dict.
        """
        before_rows  = len(self.__df)
        before_nulls = int(self.__df.isnull().sum().sum())

        self.__df = self.__df.drop_duplicates()

        num_cols = self.__df.select_dtypes(include=np.number).columns
        for col in num_cols:
            self.__df[col] = self.__df[col].fillna(self.__df[col].median())

        cat_cols = self.__df.select_dtypes(include="object").columns
        for col in cat_cols:
            mode_val = self.__df[col].mode()
            if not mode_val.empty:
                self.__df[col] = self.__df[col].fillna(mode_val[0])

        after_rows  = len(self.__df)
        after_nulls = int(self.__df.isnull().sum().sum())

        return {
            "rows_before":       before_rows,
            "rows_after":        after_rows,
            "duplicates_removed": before_rows - after_rows,
            "nulls_before":      before_nulls,
            "nulls_after":       after_nulls,
        }

    def get_splits(self, target_col: str, drop_cols: list,
                   is_classification: bool = False):
        """
        Returns X_train, X_test, y_train, y_test.
        Getter/Setter property used for test_size validation above.
        """
        df = self.__df.copy()

        missing = [c for c in [target_col] + drop_cols if c not in df.columns]
        if missing:
            raise MissingColumnError(", ".join(missing))

        # Ensure numeric types before splitting (guard against late string contamination)
        for col in NUMERIC_COLUMNS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=NUMERIC_COLUMNS)

        if len(df) < MIN_ROWS_REQUIRED:
            raise InsufficientDataError(
                f"Only {len(df)} valid rows remain for modelling. "
                f"Please use a larger or cleaner dataset."
            )

        df = pd.get_dummies(df, columns=["PolicyType"], drop_first=True)

        all_drops = list(set([target_col] + drop_cols))
        all_drops = [c for c in all_drops if c in df.columns]

        X = df.drop(columns=all_drops)
        y = df[target_col]

        stratify = y if is_classification else None
        return train_test_split(
            X, y,
            test_size=self.__test_size,
            random_state=42,
            stratify=stratify
        )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — ABSTRACT BASE CLASSES (Contracts)
# WHY: OCP — open for extension (new models), closed for modification
#      Abstract methods ensure every subclass implements train/predict
# ══════════════════════════════════════════════════════════════════════════════

class BaseModel(ABC):
    """
    Abstract base for all ML models.
    Inheritance + Abstract Methods: subclasses MUST implement train & predict.
    """

    def __init__(self):
        self._is_trained: bool = False          # protected attribute

    @abstractmethod
    def train(self, X_train, y_train) -> None:
        """Train the model on provided data."""

    @abstractmethod
    def predict(self, X) -> np.ndarray:
        """Return predictions for X."""

    def is_trained(self) -> bool:
        """Getter for training status (access modifier pattern)."""
        return self._is_trained


class BaseClassifier(BaseModel):
    """
    Extends BaseModel for classification tasks.
    Inheritance: adds predict_proba contract on top of BaseModel.
    """

    @abstractmethod
    def predict_proba(self, X) -> np.ndarray:
        """Return class probability scores for X."""


class BaseEvaluator(ABC):
    """
    Abstract base for evaluators.
    OCP: add new evaluator types without touching existing ones.
    """

    @classmethod
    @abstractmethod
    def evaluate(cls, y_true, y_pred, **kwargs) -> dict:
        """Compute and return metrics dict."""


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — CONCRETE MODELS
# WHY: Polymorphism — LinearModel and LogisticModel share the same interface;
#      the pipeline calls .train() / .predict() without caring which one
# ══════════════════════════════════════════════════════════════════════════════

class LinearModel(BaseModel):
    """
    Concrete linear regression model.
    Inheritance: extends BaseModel, fulfils its abstract contract.
    Access Modifier: __model is private — nothing outside can tamper with it.
    """

    def __init__(self):
        super().__init__()
        self.__model = LinearRegression()      # private

    def train(self, X_train, y_train) -> None:
        try:
            self.__model.fit(X_train, y_train)
            self._is_trained = True
        except Exception as e:
            raise ModelError(f"LinearModel training failed: {str(e)}")

    def predict(self, X) -> np.ndarray:
        if not self._is_trained:
            raise ModelError("LinearModel has not been trained yet.")
        try:
            return self.__model.predict(X)
        except Exception as e:
            raise ModelError(f"LinearModel prediction failed: {str(e)}")


class LogisticModel(BaseClassifier):
    """
    Concrete logistic regression classifier.
    Polymorphism: satisfies BaseModel + BaseClassifier contracts.
    """

    def __init__(self):
        super().__init__()
        self.__model = LogisticRegression(max_iter=1000)   # private

    def train(self, X_train, y_train) -> None:
        try:
            self.__model.fit(X_train, y_train)
            self._is_trained = True
        except Exception as e:
            raise ModelError(f"LogisticModel training failed: {str(e)}")

    def predict(self, X) -> np.ndarray:
        if not self._is_trained:
            raise ModelError("LogisticModel has not been trained yet.")
        try:
            return self.__model.predict(X)
        except Exception as e:
            raise ModelError(f"LogisticModel prediction failed: {str(e)}")

    def predict_proba(self, X) -> np.ndarray:
        if not self._is_trained:
            raise ModelError("LogisticModel has not been trained yet.")
        try:
            return self.__model.predict_proba(X)[:, 1]
        except Exception as e:
            raise ModelError(f"LogisticModel probability prediction failed: {str(e)}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — EVALUATORS
# WHY: SRP — evaluation is its own concern, not mixed into models
#      Class Methods — no instance state needed; evaluate() is a pure function
# ══════════════════════════════════════════════════════════════════════════════

class RegressionEvaluator(BaseEvaluator):
    """
    Evaluates regression models.
    Class Method: called on the class directly, no instance required.
    """

    @classmethod
    def evaluate(cls, y_true, y_pred, **kwargs) -> dict:
        try:
            mae  = mean_absolute_error(y_true, y_pred)
            mse  = mean_squared_error(y_true, y_pred)
            rmse = float(np.sqrt(mse))
            r2   = r2_score(y_true, y_pred)
            return {
                "MAE":      round(mae,  2),
                "MSE":      round(mse,  2),
                "RMSE":     round(rmse, 2),
                "R2_Score": round(r2,   4),
            }
        except Exception as e:
            raise PipelineError("RegressionEvaluator", str(e))


class ClassificationEvaluator(BaseEvaluator):
    """
    Evaluates classification models.
    Class Method: stateless utility — no instance needed.
    """

    @classmethod
    def evaluate(cls, y_true, y_pred, **kwargs) -> dict:
        try:
            y_prob = kwargs.get("y_prob")
            if y_prob is None:
                raise DataValidationError("y_prob is required for classification evaluation.")

            precision, recall, f1, _ = precision_recall_fscore_support(
                y_true, y_pred, average="macro", zero_division=0
            )
            auc_score = roc_auc_score(y_true, y_prob)
            cm        = confusion_matrix(y_true, y_pred).tolist()
            report    = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

            if auc_score >= 0.85:
                rating = "Good"
            elif auc_score >= 0.70:
                rating = "Average"
            else:
                rating = "Poor"

            return {
                "Performance_Rating": rating,
                "AUC_Score":         round(auc_score, 4),
                "Precision":         round(precision, 4),
                "Recall":            round(recall,    4),
                "F1_Score":          round(f1,        4),
                "Confusion_Matrix":  cm,
                "Classification_Report": report,
            }
        except AppError:
            raise
        except Exception as e:
            raise PipelineError("ClassificationEvaluator", str(e))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9 — EXECUTION PIPELINES
# WHY: OCP — each pipeline is self-contained; adding a new model type means
#      adding a new pipeline function, not editing existing ones
#      Decorator: @handle_exceptions applied uniformly
# ══════════════════════════════════════════════════════════════════════════════

@handle_exceptions
def run_linear_pipeline(processor: DataProcessor) -> dict:
    """
    Full linear regression pipeline.
    Polymorphism: uses BaseModel interface — could swap LinearModel for any future model.
    """
    X_train, X_test, y_train, y_test = processor.get_splits(
        target_col="ClaimAmount",
        drop_cols=["FraudRisk"],
        is_classification=False
    )

    model: BaseModel = LinearModel()        # typed as BaseModel (polymorphism)
    model.train(X_train, y_train)

    train_metrics = RegressionEvaluator.evaluate(y_train, model.predict(X_train))
    test_metrics  = RegressionEvaluator.evaluate(y_test,  model.predict(X_test))

    diff = abs(train_metrics["R2_Score"] - test_metrics["R2_Score"])
    if train_metrics["R2_Score"] > 0.85 and diff < 0.05:
        fit = "Good Fit"
    elif train_metrics["R2_Score"] < 0.60:
        fit = "Underfitting"
    elif diff > 0.10:
        fit = "Overfitting"
    else:
        fit = "Acceptable Fit"

    return {
        "train_metrics": train_metrics,
        "test_metrics":  test_metrics,
        "fit_analysis":  fit,
        "y_test":        y_test.tolist(),
        "y_pred":        model.predict(X_test).tolist(),
    }


@handle_exceptions
def run_logistic_pipeline(processor: DataProcessor) -> dict:
    """
    Full logistic regression pipeline.
    Polymorphism: uses BaseClassifier interface.
    """
    X_train, X_test, y_train, y_test = processor.get_splits(
        target_col="FraudRisk",
        drop_cols=["ClaimAmount"],
        is_classification=True
    )

    classifier: BaseClassifier = LogisticModel()
    classifier.train(X_train, y_train)

    y_pred = classifier.predict(X_test)
    y_prob = classifier.predict_proba(X_test)

    metrics = ClassificationEvaluator.evaluate(y_test, y_pred, y_prob=y_prob)

    fpr, tpr, _ = roc_curve(y_test, y_prob)

    return {
        "metrics": metrics,
        "fpr":     fpr.tolist(),
        "tpr":     tpr.tolist(),
        "y_test":  y_test.tolist(),
        "y_pred":  y_pred.tolist(),
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 10 — SAFE NUMERIC HELPERS
# WHY: Prevents ValueError: Unknown format code 'f' for object of type 'str'
#      when a column still has string values at display time
# ══════════════════════════════════════════════════════════════════════════════

def _safe_sum(series: pd.Series) -> float:
    """Returns the sum of a series after coercing to numeric; returns 0.0 on failure."""
    try:
        return float(pd.to_numeric(series, errors="coerce").dropna().sum())
    except Exception:
        return 0.0


def _safe_int_sum(series: pd.Series) -> int:
    """Returns integer sum of a series after coercing to numeric."""
    try:
        return int(pd.to_numeric(series, errors="coerce").dropna().sum())
    except Exception:
        return 0


def _fmt_currency(value: float) -> str:
    """Safely formats a float as an Indian Rupee string."""
    try:
        return f"₹{float(value):,.0f}"
    except (ValueError, TypeError):
        return "N/A"


def _fmt_count(value) -> str:
    """Safely formats a value as a comma-separated integer string."""
    try:
        return f"{int(value):,}"
    except (ValueError, TypeError):
        return "N/A"


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 11 — CHART HELPERS
# WHY: SRP — all matplotlib logic isolated; no chart code inside UI steps
# ══════════════════════════════════════════════════════════════════════════════

PALETTE = ["#C8860A", "#E8A820", "#E86E1A", "#F5C842", "#B06000"]
BG      = "#1A1A1A"
BG2     = "#111111"

def _style_ax(ax, fig, title: str):
    fig.patch.set_facecolor(BG2)
    ax.set_facecolor(BG)
    ax.set_title(title, color="#E8A820", fontsize=12, pad=10)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")


def _numeric_col(df: pd.DataFrame, col: str) -> pd.Series:
    """Returns a numeric Series from df[col], coercing/dropping non-numeric values."""
    return pd.to_numeric(df[col], errors="coerce").dropna()


def chart_histogram(df, col, title):
    fig, ax = plt.subplots(figsize=(6, 4))
    _style_ax(ax, fig, title)
    data = _numeric_col(df, col)
    if data.empty:
        ax.text(0.5, 0.5, "No numeric data", color="white",
                ha="center", va="center", transform=ax.transAxes)
    else:
        ax.hist(data, bins=25, color=PALETTE[0], edgecolor="black")
    ax.set_xlabel(col, color="white")
    ax.set_ylabel("Count", color="white")
    st.pyplot(fig); plt.close()


def chart_countplot(df, col, title):
    fig, ax = plt.subplots(figsize=(6, 4))
    _style_ax(ax, fig, title)
    counts = df[col].value_counts()
    if counts.empty:
        ax.text(0.5, 0.5, "No data", color="white",
                ha="center", va="center", transform=ax.transAxes)
    else:
        ax.bar(counts.index, counts.values,
               color=PALETTE[:len(counts)], edgecolor="black")
    ax.set_xlabel(col, color="white")
    ax.set_ylabel("Count", color="white")
    plt.xticks(rotation=30, color="white")
    st.pyplot(fig); plt.close()


def chart_boxplot(df, x_col, y_col, title):
    fig, ax = plt.subplots(figsize=(6, 4))
    _style_ax(ax, fig, title)
    categories = df[x_col].unique()
    data = [_numeric_col(df[df[x_col] == cat], y_col) for cat in categories]
    data = [d for d in data if not d.empty]
    if not data:
        ax.text(0.5, 0.5, "No numeric data", color="white",
                ha="center", va="center", transform=ax.transAxes)
    else:
        bp = ax.boxplot(data, patch_artist=True,
                        labels=categories[:len(data)])
        for patch, color in zip(bp["boxes"], PALETTE):
            patch.set_facecolor(color)
        for element in ["whiskers", "caps", "medians", "fliers"]:
            plt.setp(bp[element], color="white")
    ax.set_xlabel(x_col, color="white")
    ax.set_ylabel(y_col, color="white")
    plt.xticks(rotation=30, color="white")
    st.pyplot(fig); plt.close()


def chart_heatmap(df):
    fig, ax = plt.subplots(figsize=(10, 6))
    _style_ax(ax, fig, "Correlation Heatmap")
    num_df = df.apply(pd.to_numeric, errors="coerce").select_dtypes(include=np.number)
    if num_df.empty or num_df.shape[1] < 2:
        ax.text(0.5, 0.5, "Insufficient numeric data for heatmap",
                color="white", ha="center", va="center", transform=ax.transAxes)
    else:
        sns.heatmap(num_df.corr(), annot=True, fmt=".2f",
                    cmap="YlOrBr", ax=ax, annot_kws={"size": 9},
                    linewidths=0.5, linecolor="#333333")
    ax.tick_params(colors="white")
    st.pyplot(fig); plt.close()


def chart_pie(df, col, title):
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor(BG2)
    numeric_col = pd.to_numeric(df[col], errors="coerce").dropna()
    counts = numeric_col.value_counts()
    if counts.empty:
        ax.text(0.5, 0.5, "No valid data", color="white",
                ha="center", va="center", transform=ax.transAxes)
    else:
        ax.pie(counts, labels=[f"Class {int(i)}" for i in counts.index],
               colors=PALETTE[:len(counts)], autopct="%1.1f%%",
               textprops={"color": "white"})
    ax.set_title(title, color="#E8A820")
    st.pyplot(fig); plt.close()


def chart_scatter(df, x_col, y_col, title):
    fig, ax = plt.subplots(figsize=(10, 4))
    _style_ax(ax, fig, title)
    x_data = _numeric_col(df, x_col)
    y_data = _numeric_col(df, y_col)
    # Align on index
    common_idx = x_data.index.intersection(y_data.index)
    if len(common_idx) == 0:
        ax.text(0.5, 0.5, "No numeric data to plot", color="white",
                ha="center", va="center", transform=ax.transAxes)
    else:
        ax.scatter(x_data[common_idx], y_data[common_idx],
                   color=PALETTE[0], alpha=0.35, s=15)
    ax.set_xlabel(x_col, color="white")
    ax.set_ylabel(y_col, color="white")
    st.pyplot(fig); plt.close()


def chart_actual_vs_predicted(y_test, y_pred):
    fig, ax = plt.subplots(figsize=(6, 4))
    _style_ax(ax, fig, "Actual vs Predicted Claim Amount")
    ax.scatter(y_test, y_pred, color=PALETTE[0], alpha=0.35, s=12)
    mn, mx = min(y_test), max(y_test)
    ax.plot([mn, mx], [mn, mx], "w--", lw=1.5)
    ax.set_xlabel("Actual", color="white")
    ax.set_ylabel("Predicted", color="white")
    st.pyplot(fig); plt.close()


def chart_residuals(y_test, y_pred):
    residuals = [a - p for a, p in zip(y_test, y_pred)]
    fig, ax = plt.subplots(figsize=(6, 4))
    _style_ax(ax, fig, "Residual Distribution")
    ax.hist(residuals, bins=30, color=PALETTE[2], edgecolor="black")
    ax.set_xlabel("Residual", color="white")
    ax.set_ylabel("Frequency", color="white")
    st.pyplot(fig); plt.close()


def chart_confusion_matrix(cm: list):
    fig, ax = plt.subplots(figsize=(5, 4))
    _style_ax(ax, fig, "Confusion Matrix")
    sns.heatmap(np.array(cm), annot=True, fmt="d", cmap="YlOrBr",
                ax=ax, xticklabels=["Low Risk", "High Risk"],
                yticklabels=["Low Risk", "High Risk"],
                annot_kws={"size": 14},
                linewidths=0.5, linecolor="#333333")
    ax.set_ylabel("Actual",    color="white")
    ax.set_xlabel("Predicted", color="white")
    ax.tick_params(colors="white")
    st.pyplot(fig); plt.close()


def chart_roc(fpr: list, tpr: list, auc_score: float):
    fig, ax = plt.subplots(figsize=(5, 4))
    _style_ax(ax, fig, f"ROC Curve  (AUC = {auc_score:.4f})")
    ax.plot(fpr, tpr, color=PALETTE[0], lw=2.5, label=f"AUC = {auc_score:.4f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    ax.set_xlabel("False Positive Rate", color="white")
    ax.set_ylabel("True Positive Rate",  color="white")
    ax.legend(facecolor=BG, labelcolor="white")
    st.pyplot(fig); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 12 — STREAMLIT UI STEPS
# WHY: SRP — each step_*() function owns one screen only
# ══════════════════════════════════════════════════════════════════════════════

def _header(step_num: int, label: str):
    st.markdown(
        f"""<div style='background:#1A1A1A;border-left:4px solid #C8860A;
        padding:12px 18px;border-radius:4px;margin-bottom:16px;'>
        <span style='color:#C8860A;font-weight:700;font-size:13px;
        letter-spacing:2px;'>STEP {step_num}</span>
        <h2 style='color:#E8A820;margin:4px 0 0 0;font-size:24px;'>{label}</h2>
        </div>""",
        unsafe_allow_html=True
    )


def _show_sanitize_warnings(warnings: list[str], rows_removed: int):
    """Displays a collapsible warning panel when junk rows were auto-removed."""
    if not warnings:
        return
    with st.expander(
        f"⚠️ Data Quality Issues Fixed Automatically — {rows_removed} row(s) removed",
        expanded=True
    ):
        st.markdown(
            "<p style='color:#F5C842;font-size:13px;'>"
            "The following issues were detected and automatically corrected:</p>",
            unsafe_allow_html=True
        )
        for w in warnings:
            st.markdown(f"- {w}")
        st.markdown(
            "<p style='color:#B0B0B0;font-size:12px;'>"
            "Non-numeric rows (e.g. rows containing text like 'ABC' in numeric fields) "
            "have been removed. The remaining valid rows are shown below.</p>",
            unsafe_allow_html=True
        )


def step_upload():
    st.title("🛡️ Insurance Claim Risk & Analytics System")
    st.markdown(
        "<p style='color:#B0B0B0;font-size:15px;'>"
        "Upload your generated dataset to begin the analytics pipeline.</p>",
        unsafe_allow_html=True
    )
    _header(1, "Upload Dataset")

    uploaded = st.file_uploader("Upload insurance_claim_dataset.csv", type=["csv"])

    if uploaded:
        loader = DataLoader(uploaded)
        result = loader.load()

        if not result["success"]:
            _show_error(result)
            return

        raw_df = result["data"]

        # ── Sanitize immediately after load ─────────────────────────────────
        sanitizer = DataSanitizer(raw_df)
        san_result = sanitizer.sanitize()

        if not san_result["success"]:
            _show_error(san_result)
            return

        san_report = san_result["data"]
        df = sanitizer.get_dataframe()

        # Show warnings if junk rows were removed
        _show_sanitize_warnings(
            san_report["warnings"],
            san_report["rows_removed"]
        )

        st.session_state.df = df
        st.success(
            f"✅ Loaded successfully — "
            f"{san_report['valid_rows']:,} valid rows × {df.shape[1]} columns"
            + (f"  ({san_report['rows_removed']:,} junk rows auto-removed)"
               if san_report["rows_removed"] > 0 else "")
        )
        st.dataframe(df.head(8), use_container_width=True)

        st.markdown("---")
        st.markdown("### What would you like to do next?")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("➕  Add a New Customer Row", use_container_width=True):
                st.session_state.step = "add_row"
                st.rerun()
        with col2:
            if st.button("🧹  Clean the File", use_container_width=True):
                st.session_state.step = "clean"
                st.rerun()


def step_add_row():
    _header(2, "Add New Customer")
    st.markdown("<p style='color:#B0B0B0;'>Fill in the new customer's details below.</p>",
                unsafe_allow_html=True)

    with st.form("add_row_form"):
        col1, col2 = st.columns(2)
        with col1:
            age      = st.number_input("Customer Age",           min_value=0,  max_value=120, value=30)
            income   = st.number_input("Annual Income (₹)",      min_value=0,  value=500000, step=10000)
            policy   = st.selectbox("Policy Type",               ["Health", "Vehicle", "Life", "Travel"])
            premium  = st.number_input("Premium Amount (₹)",     min_value=0,  value=10000,  step=500)
            prev     = st.number_input("Previous Claims",        min_value=0,  max_value=50, value=0)
        with col2:
            duration = st.number_input("Claim Duration (days)",  min_value=0,  value=10)
            hospital = st.number_input("Hospital Expense (₹)",   min_value=0,  value=50000,  step=1000)
            veh_age  = st.number_input("Vehicle Age (years)",    min_value=0,  max_value=50, value=2)
            claim    = st.number_input("Claim Amount (₹)",       min_value=0,  value=100000, step=1000)
            fraud    = st.selectbox("Fraud Risk",                [0, 1],
                                    format_func=lambda x: "0 — Low Risk" if x == 0 else "1 — High Risk")

        submitted = st.form_submit_button("✅  Add Row")

    if submitted:
        row = {
            "CustomerAge": age, "AnnualIncome": income,
            "PolicyType": policy, "PremiumAmount": premium,
            "PreviousClaims": prev, "ClaimDuration": duration,
            "HospitalExpense": hospital, "VehicleAge": veh_age,
            "ClaimAmount": claim, "FraudRisk": fraud,
        }
        processor = DataProcessor(st.session_state.df)
        result    = processor.add_row(row)

        if not result["success"]:
            _show_error(result)
        else:
            st.session_state.df = result["data"]
            st.success(f"✅ Row added! Dataset now has {len(result['data']):,} rows.")
            st.dataframe(result["data"].tail(3), use_container_width=True)

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("➕  Add Another Row", use_container_width=True):
            st.rerun()
    with col2:
        if st.button("🧹  Proceed to Clean File", use_container_width=True):
            st.session_state.step = "clean"
            st.rerun()


def step_clean():
    _header(3, "Data Cleaning")

    df        = st.session_state.df
    processor = DataProcessor(df)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows",      _fmt_count(df.shape[0]))
    col2.metric("Missing Values",  int(df.isnull().sum().sum()))
    col3.metric("Duplicate Rows",  int(df.duplicated().sum()))

    st.markdown("---")

    if st.button("🚀  Run Cleaning", use_container_width=True):
        result = processor.clean()

        if not result["success"]:
            _show_error(result)
            return

        report = result["data"]
        st.session_state.df = processor.get_dataframe()

        st.success("✅ Dataset cleaned successfully.")

        c1, c2, c3 = st.columns(3)
        c1.metric("Rows After",          report["rows_after"],
                  delta=f'-{report["duplicates_removed"]} duplicates removed')
        c2.metric("Missing Values After", report["nulls_after"])
        c3.metric("Rows Removed",         report["duplicates_removed"])

        st.dataframe(st.session_state.df.head(6), use_container_width=True)

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📊  Proceed to EDA & ML", use_container_width=True):
            st.session_state.step = "eda_ml"
            st.rerun()
    with col2:
        csv = st.session_state.df.to_csv(index=False).encode()
        st.download_button("⬇️  Download Cleaned CSV", csv,
                           "cleaned_insurance_data.csv", "text/csv",
                           use_container_width=True)


def step_eda_ml():
    df = st.session_state.df.copy()

    # ── Guard: re-sanitize in case the df still has mixed types ─────────────
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[c for c in NUMERIC_COLUMNS if c in df.columns])

    if df.empty:
        st.error(
            "**No valid numeric data found.**\n\n"
            "All rows appear to contain non-numeric values in required columns. "
            "Please go back and upload a valid dataset."
        )
        if st.button("⬅️  Back to Upload"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
        return

    _header(4, "EDA & Machine Learning Analysis")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Exploratory Data Analysis",
        "📉 Linear Regression",
        "🔍 Logistic Regression",
        "⬇️  Download & Exit",
    ])

    # ── TAB 1: EDA ────────────────────────────────────────────────────────────
    with tab1:
        st.header("Exploratory Data Analysis")

        # KPI row — use safe helpers to avoid ValueError on string columns
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Customers",         _fmt_count(df.shape[0]))
        c2.metric("Total Claim Amount",      _fmt_currency(_safe_sum(df["ClaimAmount"])))
        c3.metric("Total Premium Collected", _fmt_currency(_safe_sum(df["PremiumAmount"])))
        c4.metric("Fraud Risk Count",        _fmt_count(_safe_int_sum(df["FraudRisk"])))

        st.markdown("---")
        st.subheader("📋 Summary Statistics")
        numeric_df = df.apply(pd.to_numeric, errors="coerce")
        st.dataframe(numeric_df.describe().round(2), use_container_width=True)

        st.markdown("---")
        st.subheader("📊 Distributions")
        col1, col2 = st.columns(2)
        with col1:
            chart_histogram(df, "CustomerAge",   "Customer Age Distribution")
        with col2:
            chart_countplot(df, "PolicyType",    "Policy Type Distribution")

        col3, col4 = st.columns(2)
        with col3:
            chart_histogram(df, "ClaimAmount",   "Claim Amount Distribution")
        with col4:
            chart_histogram(df, "PremiumAmount", "Premium Amount Distribution")

        st.markdown("---")
        st.subheader("📦 Boxplots (Outlier Detection)")
        col5, col6 = st.columns(2)
        with col5:
            chart_boxplot(df, "PolicyType", "ClaimAmount",
                          "Claim Amount by Policy Type")
        with col6:
            chart_boxplot(df, "PolicyType", "HospitalExpense",
                          "Hospital Expense by Policy Type")

        st.markdown("---")
        st.subheader("🎯 Fraud Risk Distribution")
        col7, col8 = st.columns(2)
        with col7:
            chart_pie(df, "FraudRisk", "Fraud Risk Distribution")
        with col8:
            chart_scatter(df, "CustomerAge", "ClaimAmount",
                          "Age vs Claim Amount")

        st.markdown("---")
        st.subheader("🔥 Correlation Heatmap")
        chart_heatmap(df)

        st.markdown("---")
        st.subheader("🔗 Previous Claims vs Claim Amount")
        chart_scatter(df, "PreviousClaims", "ClaimAmount",
                      "Previous Claims vs Claim Amount")

    # ── TAB 2: LINEAR REGRESSION ──────────────────────────────────────────────
    with tab2:
        st.header("Linear Regression — Predicting Claim Amount")
        st.markdown("<p style='color:#B0B0B0;'>Target: <b>ClaimAmount</b></p>",
                    unsafe_allow_html=True)

        if st.button("▶  Run Linear Regression", key="run_linear"):
            with st.spinner("Training Linear Regression model..."):
                processor = DataProcessor(df)
                result    = run_linear_pipeline(processor)

            if not result["success"]:
                _show_error(result)
                return

            res = result["data"]
            st.success("✅ Model trained successfully.")

            # Metrics
            st.subheader("📊 Model Performance")
            train_m = res["train_metrics"]
            test_m  = res["test_metrics"]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("MAE (Test)",       _fmt_currency(test_m["MAE"]))
            c2.metric("RMSE (Test)",      _fmt_currency(test_m["RMSE"]))
            c3.metric("R² Score (Test)",  test_m["R2_Score"])
            c4.metric("R² Score (Train)", train_m["R2_Score"])

            # Train vs Test table
            st.subheader("📋 Train vs Test Comparison")
            comparison = pd.DataFrame({
                "Metric": ["MAE", "MSE", "RMSE", "R²"],
                "Train":  [train_m["MAE"], train_m["MSE"],
                           train_m["RMSE"], train_m["R2_Score"]],
                "Test":   [test_m["MAE"],  test_m["MSE"],
                           test_m["RMSE"],  test_m["R2_Score"]],
            })
            st.dataframe(comparison.set_index("Metric"), use_container_width=True)

            # Fit analysis
            fit = res["fit_analysis"]
            st.subheader("🔍 Fit Analysis")
            if fit == "Good Fit":
                st.success(f"✅ **{fit}** — Model generalises well to unseen data.")
            elif fit == "Overfitting":
                st.warning(f"⚠️ **{fit}** — Train R² significantly higher than Test R².")
            elif fit == "Underfitting":
                st.error(f"❌ **{fit}** — R² is too low; model is too simple.")
            else:
                st.info(f"ℹ️ **{fit}**")

            # Charts
            col1, col2 = st.columns(2)
            with col1:
                chart_actual_vs_predicted(res["y_test"], res["y_pred"])
            with col2:
                chart_residuals(res["y_test"], res["y_pred"])

    # ── TAB 3: LOGISTIC REGRESSION ────────────────────────────────────────────
    with tab3:
        st.header("Logistic Regression — Predicting Fraud Risk")
        st.markdown("<p style='color:#B0B0B0;'>Target: <b>FraudRisk</b> (0 = Low, 1 = High)</p>",
                    unsafe_allow_html=True)

        if st.button("▶  Run Logistic Regression", key="run_logistic"):
            with st.spinner("Training Logistic Regression model..."):
                processor = DataProcessor(df)
                result    = run_logistic_pipeline(processor)

            if not result["success"]:
                _show_error(result)
                return

            res     = result["data"]
            metrics = res["metrics"]
            st.success("✅ Classifier trained successfully.")

            # Summary metrics
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("AUC Score",   metrics["AUC_Score"])
            c2.metric("Precision",   metrics["Precision"])
            c3.metric("Recall",      metrics["Recall"])
            c4.metric("F1 Score",    metrics["F1_Score"])

            # Rating
            rating = metrics["Performance_Rating"]
            st.subheader("🎯 Classifier Performance Rating")
            if rating == "Good":
                st.success(f"🏆 **{rating}** — AUC ≥ 0.85. Excellent discrimination ability.")
            elif rating == "Average":
                st.warning(f"⚠️ **{rating}** — AUC between 0.70 – 0.85. Acceptable performance.")
            else:
                st.error(f"❌ **{rating}** — AUC < 0.70. Model needs improvement.")

            # Classification report
            st.subheader("📋 Classification Report")
            report_df = pd.DataFrame(metrics["Classification_Report"]).transpose().round(3)
            st.dataframe(report_df, use_container_width=True)

            # Charts
            col1, col2 = st.columns(2)
            with col1:
                chart_confusion_matrix(metrics["Confusion_Matrix"])
            with col2:
                chart_roc(res["fpr"], res["tpr"], metrics["AUC_Score"])

    # ── TAB 4: DOWNLOAD & EXIT ────────────────────────────────────────────────
    with tab4:
        st.header("⬇️ Download Results & Exit")
        st.success("🎉 Analysis pipeline complete!")

        col1, col2 = st.columns(2)
        with col1:
            csv = df.to_csv(index=False).encode()
            st.download_button("⬇️  Download Final Dataset (CSV)",
                               csv, "final_insurance_data.csv",
                               "text/csv", use_container_width=True)
        with col2:
            if st.button("🔄  Start Over with New File",
                         use_container_width=True):
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.rerun()

        st.markdown("---")
        st.markdown(
            "<p style='color:#555;text-align:center;font-size:12px;'>"
            "Insurance Claim Risk & Analytics System — "
            "Built with Python, Streamlit & Scikit-learn</p>",
            unsafe_allow_html=True
        )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 13 — PAGE CONFIG & ROUTING
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Insurance Analytics System",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background-color: #0D0D0D; }
    [data-testid="stSidebar"]          { background-color: #111111; }
    h1, h2, h3                         { color: #E8A820; }
    .stButton > button {
        background-color: #C8860A !important;
        color: black !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 6px !important;
    }
    .stButton > button:hover {
        background-color: #E8A820 !important;
    }
    .stTabs [data-baseweb="tab"] {
        color: #B0B0B0;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        color: #E8A820 !important;
        border-bottom: 2px solid #C8860A !important;
    }
    .stMetric label { color: #B0B0B0 !important; }
    .stMetric [data-testid="stMetricValue"] { color: #E8A820 !important; }
    .stDataFrame { background-color: #1A1A1A; }
</style>
""", unsafe_allow_html=True)

# Session state defaults
if "df"   not in st.session_state: st.session_state.df   = None
if "step" not in st.session_state: st.session_state.step = "upload"

# Sidebar step indicator
with st.sidebar:
    st.markdown("## 🛡️ Pipeline Steps")
    steps = {
        "upload":  "1 — Upload Dataset",
        "add_row": "2 — Add Customer Row",
        "clean":   "3 — Clean Data",
        "eda_ml":  "4 — EDA & ML Analysis",
    }
    for key, label in steps.items():
        color = "#C8860A" if st.session_state.step == key else "#444"
        st.markdown(
            f"<div style='padding:6px 12px;border-left:3px solid {color};"
            f"margin-bottom:6px;color:{'#E8A820' if st.session_state.step==key else '#777'};'>"
            f"{label}</div>",
            unsafe_allow_html=True
        )

# Router
ROUTES = {
    "upload":  step_upload,
    "add_row": step_add_row,
    "clean":   step_clean,
    "eda_ml":  step_eda_ml,
}

current_step = st.session_state.get("step", "upload")
if current_step in ROUTES:
    ROUTES[current_step]()
else:
    st.error(f"[404] Unknown step: '{current_step}'. Please refresh the page.")
    st.session_state.step = "upload"
    st.rerun()
