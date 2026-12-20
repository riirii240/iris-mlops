import joblib
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


def train():
    X, y = load_iris(return_X_y=True)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Iris-MLOps")

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
        ),
    }

    best_score = -1
    best_model = None
    best_name = None

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)

            predictions = model.predict(X_val)

            accuracy = accuracy_score(y_val, predictions)

            f1 = f1_score(
                y_val,
                predictions,
                average="macro",
            )

            mlflow.log_param("model_type", name)
            mlflow.log_params(model.get_params())

            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("f1_macro", f1)

            mlflow.sklearn.log_model(
                model,
                name="model",
                serialization_format="cloudpickle",
            )

            print(f"{name}: accuracy={accuracy:.4f} f1_macro={f1:.4f}")

            if f1 > best_score:
                best_score = f1
                best_model = model
                best_name = name

    print("Best model:", best_name)
    print("F1-score:", best_score)

    if best_score < 0.999:
        raise ValueError("Model validation failed")

    joblib.dump(best_model, "model.joblib")


if __name__ == "__main__":
    train()
