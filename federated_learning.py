
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.preprocessing import StandardScaler

from energy_config import CLIENT_CONFIG
from energy_aware_selection import select_clients, select_balanced_clients
from energy_simulator import (
    charge_clients,
    create_energy_state,
)
from security.defense import defend_update


PROJECT_DIR = Path(__file__).resolve().parent
CLIENT_DIR = PROJECT_DIR / "CLIENT_DATA"
TEST_FILE = PROJECT_DIR / "data" / "independent_test.csv"
ENERGY_LOG_FILE = PROJECT_DIR / "energy_federated_rounds.csv"
ENERGY_LOG_FIELDS = [
    "Round",
    "Client",
    "Participated",
    "Energy_Before",
    "Energy_Used",
    "Energy_Remaining",
]

NUMBER_OF_CLIENTS = 5
ROUNDS = 5
LOCAL_EPOCHS = 3
RANDOM_SEED = 42
def write_live_event(log_file, event):
    json.dump(event, log_file)
    log_file.write("\n")
    log_file.flush()
LABEL_COLUMN = "Label"


def build_energy_round_rows(
    round_number,
    energy_before,
    energy_state,
    selected_clients,
    energy_used,
):
    """Create one energy and participation record for each client."""
    return [
        {
            "Round": round_number,
            "Client": client_id,
            "Participated": client_id in selected_clients,
            "Energy_Before": energy_before[client_id],
            "Energy_Used": energy_used.get(client_id, 0.0),
            "Energy_Remaining": energy_state[client_id],
        }
        for client_id in CLIENT_CONFIG
    ]


def save_energy_round_log(rows, output_path):
    """Write a new log file without replacing an earlier experiment."""
    with output_path.open("x", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=ENERGY_LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def load_dataset(file_path):
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    df = pd.read_csv(file_path)

    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"Missing '{LABEL_COLUMN}' in {file_path.name}")

    labels = pd.to_numeric(df[LABEL_COLUMN], errors="coerce")

    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(
            f"{file_path.name} must contain only labels 0 and 1."
        )

    features = df.drop(columns=[LABEL_COLUMN]).apply(
        pd.to_numeric, errors="coerce"
    )
    features = features.replace([np.inf, -np.inf], np.nan)

    valid_rows = features.notna().all(axis=1)
    features = features.loc[valid_rows].reset_index(drop=True)
    labels = labels.loc[valid_rows].astype(int).reset_index(drop=True)

    if features.empty:
        raise ValueError(f"No valid rows in {file_path.name}")

    if features.shape[1] == 0:
        raise ValueError(f"No feature columns in {file_path.name}")

    return features, labels


def average_client_models(client_models, client_sizes):
    if not client_models or len(client_models) != len(client_sizes):
        raise ValueError("Client models and sizes must match.")

    total_size = sum(client_sizes)

    if total_size <= 0:
        raise ValueError("Total client training size must be positive.")

    coefficients = sum(
        model.coef_ * size
        for model, size in zip(client_models, client_sizes)
    ) / total_size

    intercepts = sum(
        model.intercept_ * size
        for model, size in zip(client_models, client_sizes)
    ) / total_size

    return coefficients, intercepts


def build_model_update(global_model, local_model):
    """Return the local model parameter change relative to the global model."""
    coefficient_delta = (
        local_model.coef_.copy() - global_model.coef_.copy()
    )
    intercept_delta = (
        local_model.intercept_.copy() - global_model.intercept_.copy()
    )
    return np.concatenate(
        (
            coefficient_delta.ravel(),
            intercept_delta.ravel(),
        )
    )


def apply_model_update(global_model, defended_update):
    """Apply a defended parameter change without changing the source update."""
    coefficient_size = global_model.coef_.size
    coefficient_delta = defended_update[:coefficient_size].reshape(
        global_model.coef_.shape
    )
    intercept_delta = defended_update[coefficient_size:].reshape(
        global_model.intercept_.shape
    )

    return (
        global_model.coef_.copy() + coefficient_delta,
        global_model.intercept_.copy() + intercept_delta,
    )


def prepare_data():
    client_frames = []
    feature_columns = None

    for client_id in range(1, NUMBER_OF_CLIENTS + 1):
        client_file = CLIENT_DIR / f"iot_client_{client_id}.csv"
        X, y = load_dataset(client_file)

        if feature_columns is None:
            feature_columns = list(X.columns)
        elif list(X.columns) != feature_columns:
            raise ValueError(
                f"Feature columns or order differ in "
                f"{client_file.name}."
            )

        if set(y.unique()) != {0, 1}:
            raise ValueError(
                f"{client_file.name} must contain both classes."
            )

        client_frames.append((X, y))

    X_test, y_test = load_dataset(TEST_FILE)

    if list(X_test.columns) != feature_columns:
        raise ValueError(
            "Independent test feature columns or order do not match "
            "the client training data."
        )

    # Fit preprocessing on training data only.
    X_all_train = pd.concat(
        [X for X, _ in client_frames],
        ignore_index=True,
    )

    scaler = StandardScaler()
    scaler.fit(X_all_train)

    scaled_clients = []

    for X, y in client_frames:
        scaled_clients.append(
            (scaler.transform(X), y.to_numpy(dtype=int))
        )

    X_test_scaled = scaler.transform(X_test)

    print("Training records:", len(X_all_train))
    print("Independent test records:", len(X_test))
    print("Scaler fitted on training records only.")

    print("\nIndependent test class counts:")
    print(y_test.value_counts().sort_index().rename(
        index={0: "Normal", 1: "DDoS"}
    ))

    return (
        scaled_clients,
        X_test_scaled,
        y_test.to_numpy(dtype=int),
    )


def create_poisoned_client_data(client_data, malicious_client, poison_rate):
    """Copy client data and flip a deterministic share of one client's labels."""
    if not 1 <= malicious_client <= len(client_data):
        raise ValueError("Malicious client must refer to a loaded client.")
    if not 0.0 <= poison_rate <= 1.0:
        raise ValueError("Poison rate must be between 0.0 and 1.0.")

    poisoned_data = [(X, y.copy()) for X, y in client_data]
    labels = poisoned_data[malicious_client - 1][1]
    flip_count = int(round(len(labels) * poison_rate))
    if flip_count:
        rng = np.random.default_rng(RANDOM_SEED + malicious_client)
        indices = rng.choice(len(labels), size=flip_count, replace=False)
        labels[indices] = 1 - labels[indices]
    return poisoned_data


ROUND_METRIC_FIELDS = [
    "Strategy",
    "Round",
    "Participating_Clients",
    "Energy_Used",
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "False_Positive_Rate",
]
POISONING_ROUND_METRIC_FIELDS = [
    "Configuration",
    "Round",
    "Accuracy",
    "DDoS_Recall",
    "Malicious_Client",
    "Poison_Rate",
    "Malicious_Client_Selected",
    "Defense_Decision",
]
MULTI_SEED_RESULT_FIELDS = [
    "Seed",
    "Strategy",
    "Accuracy",
    "Precision",
    "DDoS_Recall",
    "F1_Score",
    "Total_Participations",
    "Total_Simulated_Energy_Used",
    "Normal_Precision",
    "Normal_Recall",
    "Normal_F1_Score",
    "DDoS_Precision",
    "DDoS_F1_Score",
    "Client_1_Participations",
    "Client_2_Participations",
    "Client_3_Participations",
    "Client_4_Participations",
    "Client_5_Participations",
]
PARTICIPATION_FIELDS = ["Strategy"] + ENERGY_LOG_FIELDS
COMPARISON_SUMMARY_FIELDS = [
    "Strategy",
    "Communication_Rounds",
    "Total_Participations",
    "Total_Simulated_Energy_Used",
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "False_Positive_Rate",
]


def calculate_metrics(y_true, predictions):
    """Calculate binary classification metrics with label 1 as positive."""
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        matrix.ravel()
    )
    false_positive_rate = (
        false_positive / (false_positive + true_negative)
        if false_positive + true_negative
        else 0.0
    )

    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1_Score": f1_score(y_true, predictions, zero_division=0),
        "False_Positive_Rate": false_positive_rate,
    }


def calculate_per_class_metrics(y_true, predictions):
    """Calculate precision, recall, and F1 for Normal and DDoS separately."""
    return {
        "Normal_Precision": precision_score(
            y_true, predictions, pos_label=0, zero_division=0
        ),
        "Normal_Recall": recall_score(
            y_true, predictions, pos_label=0, zero_division=0
        ),
        "Normal_F1_Score": f1_score(
            y_true, predictions, pos_label=0, zero_division=0
        ),
        "DDoS_Precision": precision_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
        "DDoS_Recall": recall_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
        "DDoS_F1_Score": f1_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
    }


def run_federated_experiment(
    client_data,
    X_test,
    y_test,
    energy_aware=False,
    track_energy=False,
    selection_mode="standard",
    energy_weight=0.4,
    data_weight=0.3,
    fairness_weight=0.3,
    defense_enabled=True,
    configuration=None,
    malicious_client=None,
    poison_rate=0.0,
    seed=RANDOM_SEED,
    live_log=None,
    run_id=None,
):
    run_started_at = time.perf_counter()
    """Run one policy from the same deterministic initial model."""
    first_X, first_y = client_data[0]
    global_model = SGDClassifier(
        loss="log_loss",
        random_state=seed,
        max_iter=1000,
        tol=1e-3,
    )
    initial_size = min(100, len(first_X))
    global_model.partial_fit(
        first_X[:initial_size],
        first_y[:initial_size],
        classes=np.array([0, 1]),
    )

    strategy = configuration or {
        "standard": "Standard FedAvg",
        "energy": "Energy-aware FedAvg",
        "balanced": "Balanced FedAvg",
    }.get(selection_mode, "Standard FedAvg")
    if energy_aware:
        selection_mode = "energy"
    if live_log is not None:
        track_energy = True
    energy_state = create_energy_state() if track_energy else None
    if live_log is not None:
        write_live_event(
            live_log,
            {
                "event": "start",
                "run_id": run_id,
                "mode": selection_mode,
                "malicious_client": malicious_client,
                "poison_rate": (
                    poison_rate if malicious_client is not None else None
                ),
                "defense_enabled": defense_enabled,
                "clients": list(range(1, len(client_data) + 1)),
                "start_energy": energy_state.copy(),
            },
        )
    last_selected_round = {
        f"client{number}": 0 for number in range(1, len(client_data) + 1)
    }
    client_numbers = {
        f"client{number}": number
        for number in range(1, len(client_data) + 1)
    }
    if track_energy and set(client_numbers) != set(CLIENT_CONFIG):
        raise ValueError(
            "Energy configuration must match the loaded training clients."
        )

    participation_rows = []
    round_metrics = []
    defense_counts = {"accepted": 0, "flagged": 0, "reduced": 0, "rejected": 0}
    poisoning_round_metrics = []
    print(f"\nStarting {strategy}...")

    for round_no in range(1, ROUNDS + 1):
        client_models = []
        client_sizes = []
        energy_used = {}
        energy_before = energy_state.copy() if track_energy else {}
        balanced_scores = {}
        round_defense = {}
        if selection_mode == "energy":
            selected_clients = select_clients(energy_state)
            selected_client_ids = [
                client_numbers[client_id]
                for client_id in selected_clients
            ]
        elif selection_mode == "balanced":
            ddos_counts = {
                f"client{idx}": int((y == 1).sum())
                for idx, (_, y) in enumerate(client_data, start=1)
            }
            max_ddos = max(ddos_counts.values()) or 1
            selected_clients,balanced_scores = select_balanced_clients(
                energy_state,
                round_no,
                ROUNDS,
                last_selected_round,
                ddos_counts,
                max_ddos,
                energy_weight,
                data_weight,
                fairness_weight,
                return_scores=True,
            )
            selected_client_ids = [
                client_numbers[client_id]
                for client_id in selected_clients
            ]
        else:
            selected_client_ids = list(range(1, len(client_data) + 1))
            selected_clients = [
                f"client{client_id}"
                for client_id in selected_client_ids
            ]

        for client_id in selected_clients:
            last_selected_round[client_id] = round_no

        print(f"\nRound {round_no}/{ROUNDS}")
        print("  Participating clients:", selected_client_ids)
        malicious_client_selected = (
            malicious_client in selected_client_ids
            if malicious_client is not None
            else False
        )
        malicious_decision = (
            "Not selected" if malicious_client is not None else "No malicious client"
        )

        if not selected_client_ids:
            print("  No clients meet the energy threshold; stopping.")
            if track_energy:
                participation_rows.extend(
                    build_energy_round_rows(
                        round_no,
                        energy_before,
                        energy_state,
                        selected_clients,
                        energy_used,
                    )
                )
            break

        round_updates = []
        for client_id in selected_client_ids:
            X_client, y_client = client_data[client_id - 1]
            local_model = SGDClassifier(
                loss="log_loss",
                random_state=seed + client_id,
            )
            local_model.coef_ = global_model.coef_.copy()
            local_model.intercept_ = global_model.intercept_.copy()
            local_model.classes_ = global_model.classes_.copy()
            local_model.n_features_in_ = global_model.n_features_in_

            rng = np.random.default_rng(
                seed + round_no * 100 + client_id
            )
            for _ in range(LOCAL_EPOCHS):
                indices = rng.permutation(len(X_client))
                local_model.partial_fit(
                    X_client[indices],
                    y_client[indices],
                )

            round_updates.append({
                "client_id": f"client{client_id}",
                "client_number": client_id,
                "dataset_size": len(X_client),
                "model": local_model,
                "update": build_model_update(global_model, local_model),
            })

            if track_energy:
                energy_used.update(
                    charge_clients(
                        [f"client{client_id}"],
                        energy_state,
                    )
                )

        if track_energy:
            participation_rows.extend(
                build_energy_round_rows(
                    round_no,
                    energy_before,
                    energy_state,
                    selected_clients,
                    energy_used,
                )
            )

        peer_update_arrays = [
            entry["update"].copy()
            for entry in round_updates
        ]
        peer_norms = [
            float(np.linalg.norm(update))
            for update in peer_update_arrays
        ]
        median_peer_norm = (
            float(np.median(peer_norms))
            if peer_norms
            else 1.0
        )
        clipping_limit = max(1.0, median_peer_norm * 1.5)

        for entry_index, entry in enumerate(round_updates):
            if defense_enabled:
                result = defend_update(
                    entry["update"],
                    client_id=entry["client_id"],
                    round_number=round_no,
                    peer_updates=[
                        peer_entry["update"].copy()
                        for peer_index, peer_entry in enumerate(round_updates)
                        if peer_index != entry_index
                    ],
                    reference_update=None,
                    max_norm=clipping_limit,
                    suspicious_z_score=10000.0,
                    reject_z_score=10000.0,
                )
            else:
                result = {
                    "decision": "defense off",
                    "reason": "Defense disabled for poisoning comparison.",
                    "defended_update": entry["update"].copy(),
                }

            print(
                f"  Security {entry['client_id']}: "
                f"{result['decision']} - {result['reason']}"
            )

            decision = result["decision"]
            round_defense[entry["client_id"]] = decision

            if decision in defense_counts:
                defense_counts[decision] += 1
            if entry["client_number"] == malicious_client:
                malicious_decision = result["decision"].title()

            if result["decision"] == "rejected":
                continue

            defended_update = result["defended_update"]
            defended_coefficients, defended_intercept = apply_model_update(
                global_model,
                defended_update,
            )
            defended_model = SGDClassifier(
                loss="log_loss",
                random_state=seed + entry["client_number"],
            )
            defended_model.coef_ = defended_coefficients.copy()
            defended_model.intercept_ = defended_intercept.copy()
            defended_model.classes_ = global_model.classes_.copy()
            defended_model.n_features_in_ = global_model.n_features_in_

            client_models.append(defended_model)
            client_sizes.append(entry["dataset_size"])

        if client_models:
            global_model.coef_, global_model.intercept_ = (
                average_client_models(client_models, client_sizes)
            )
        else:
            print("  Security: no accepted or reduced updates; global model unchanged.")

        predictions = global_model.predict(X_test)
        metrics = calculate_metrics(y_test, predictions)

        round_metrics.append(
            {
                "Strategy": strategy,
                "Round": round_no,
                "Participating_Clients": len(selected_client_ids),
                "Energy_Used": sum(energy_used.values()),
                **metrics,
            }
        )

        round_log_data = {
            "round": round_no,
            "selected": selected_client_ids,
            "energy_left": energy_state.copy() if track_energy else {},
            "defense": round_defense.copy(),
            "balanced_scores": balanced_scores.copy(),
            "malicious_client": malicious_client,
            "malicious_client_selected": malicious_client_selected,
        }
        if live_log is not None:
            write_live_event(
                live_log,
                {
                    "event": "round",
                    **round_log_data,
                    "accuracy": metrics["Accuracy"],
                },
            )

        if configuration is not None:
            poisoning_round_metrics.append(
                {
                    "Configuration": configuration,
                    "Round": round_no,
                    "Accuracy": metrics["Accuracy"],
                    "DDoS_Recall": metrics["Recall"],
                    "Malicious_Client": malicious_client,
                    "Poison_Rate": poison_rate,
                    "Malicious_Client_Selected": malicious_client_selected,
                    "Defense_Decision": malicious_decision,
                }
            )
        print(f"  Accuracy:  {metrics['Accuracy']:.4f}")
        print(f"  Precision: {metrics['Precision']:.4f}")
        print(f"  Recall:    {metrics['Recall']:.4f}")
        print(f"  F1-score:  {metrics['F1_Score']:.4f}")
        print(f"  FPR:       {metrics['False_Positive_Rate']:.4f}")

    final_predictions = global_model.predict(X_test)
    final_metrics = calculate_metrics(y_test, final_predictions)
    final_per_class_metrics = calculate_per_class_metrics(
        y_test,
        final_predictions,
    )

    print(f"\nFinal {strategy} test results")
    for metric_name, metric_value in final_metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")
    print("\nConfusion matrix (rows=actual, columns=predicted):")
    print(confusion_matrix(y_test, final_predictions, labels=[0, 1]))
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            final_predictions,
            labels=[0, 1],
            target_names=["Normal", "DDoS"],
            zero_division=0,
        )
    )
    if live_log is not None:
        participations = {
            f"client{number}": sum(
                1
                for row in participation_rows
                if row["Client"] == f"client{number}"
                and row["Participated"]
            )
            for number in range(1, len(client_data) + 1)
        }

        total_simulated_energy = sum(
            row["Energy_Used"] for row in participation_rows
        )

        write_live_event(
            live_log,
            {
                "event": "finished",
                "duration_seconds": round(time.perf_counter() - run_started_at, 2),
                "total_simulated_energy": total_simulated_energy,
                "participations": participations,
            },
        )
    return {
        "strategy": strategy,
        "participation_rows": participation_rows,
        "round_metrics": round_metrics,
        "poisoning_round_metrics": poisoning_round_metrics,
        "final_metrics": final_metrics,
        "final_per_class_metrics": final_per_class_metrics,
        "defense_counts": defense_counts,
    }


def write_new_csv(output_path, fieldnames, rows):
    """Create a CSV without replacing an earlier result."""
    with output_path.open("x", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_comparison_results(results, results_dir):
    """Save participation, round metrics, and final policy summaries."""
    results_dir.mkdir(parents=True, exist_ok=False)

    participation_rows = []
    round_metrics = []
    defense_counts = {"accepted": 0, "flagged": 0, "reduced": 0, "rejected": 0}
    summary_rows = []

    for result in results:
        strategy = result["strategy"]
        participation_rows.extend(
            {"Strategy": strategy, **row}
            for row in result["participation_rows"]
        )
        round_metrics.extend(result["round_metrics"])

        total_energy = sum(
            row["Energy_Used"] for row in result["participation_rows"]
        )
        total_participations = sum(
            row["Participated"] for row in result["participation_rows"]
        )
        summary_rows.append(
            {
                "Strategy": strategy,
                "Communication_Rounds": len(result["round_metrics"]),
                "Total_Participations": total_participations,
                "Total_Simulated_Energy_Used": total_energy,
                **result["final_metrics"],
            }
        )

    write_new_csv(
        results_dir / "participation.csv",
        PARTICIPATION_FIELDS,
        participation_rows,
    )
    write_new_csv(
        results_dir / "round_metrics.csv",
        ROUND_METRIC_FIELDS,
        round_metrics,
    )
    write_new_csv(
        results_dir / "comparison_summary.csv",
        COMPARISON_SUMMARY_FIELDS,
        summary_rows,
    )
    print("\nComparison summary:")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("Comparison files saved in:", results_dir)


def save_poisoning_round_results(rows, output_path):
    """Save one read-friendly row per poisoning experiment round."""
    write_new_csv(output_path, POISONING_ROUND_METRIC_FIELDS, rows)
    print("Poisoning round results saved in:", output_path)


def build_multi_seed_result_row(seed, result):
    """Summarize one seeded run using existing metrics and participation logs."""
    client_counts = {
        f"Client_{client_id}_Participations": sum(
            row["Client"] == f"client{client_id}" and row["Participated"]
            for row in result["participation_rows"]
        )
        for client_id in range(1, NUMBER_OF_CLIENTS + 1)
    }
    return {
        "Seed": seed,
        "Strategy": result["strategy"],
        "Accuracy": result["final_metrics"]["Accuracy"],
        "Precision": result["final_metrics"]["Precision"],
        "DDoS_Recall": result["final_metrics"]["Recall"],
        "F1_Score": result["final_metrics"]["F1_Score"],
        "Total_Participations": sum(
            row["Participated"] for row in result["participation_rows"]
        ),
        "Total_Simulated_Energy_Used": sum(
            row["Energy_Used"] for row in result["participation_rows"]
        ),
        **result["final_per_class_metrics"],
        **client_counts,
    }


def save_multi_seed_results(rows, output_path):
    """Save seeded evaluations and print mean, spread, minimum, and maximum."""
    write_new_csv(output_path, MULTI_SEED_RESULT_FIELDS, rows)
    frame = pd.DataFrame(rows)
    summary_columns = [
        "Accuracy",
        "Precision",
        "DDoS_Recall",
        "F1_Score",
        "Total_Participations",
        "Total_Simulated_Energy_Used",
    ]
    summary = frame.groupby("Strategy")[summary_columns].agg(
        ["mean", "std", "min", "max"]
    )
    print("\nMulti-seed mean/std/min/max summary:")
    print(summary.to_string())

    energy_rows = frame[frame["Strategy"] == "Energy-aware FedAvg"]
    participation_columns = [
        f"Client_{client_id}_Participations"
        for client_id in range(1, NUMBER_OF_CLIENTS + 1)
    ]
    if all(energy_rows[column].nunique() == 1 for column in participation_columns):
        print(
            "Energy-aware client selection was deterministic across seeds; "
            "only stochastic training behavior varied."
        )
    else:
        print("Energy-aware client participation varied across seeds.")
    print("Multi-seed results saved in:", output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Train and compare standard and energy-aware FedAvg."
    )
    parser.add_argument(
        "--selection",
        choices=["standard", "energy", "balanced"],
        default="standard",
        help="Client selection mode.",
    )
    parser.add_argument("--w-energy", type=float, default=0.4)
    parser.add_argument("--w-data", type=float, default=0.3)
    parser.add_argument("--w-fairness", type=float, default=0.3)
    policy_group = parser.add_mutually_exclusive_group()
    policy_group.add_argument(
        "--energy-aware",
        action="store_true",
        help="Train using simulated energy-aware client selection.",
    )
    policy_group.add_argument(
        "--compare-energy",
        action="store_true",
        help="Run standard and energy-aware FedAvg with matched inputs.",
    )
    policy_group.add_argument(
        "--multi-seed-evaluation",
        action="store_true",
        help="Run standard and energy-aware FedAvg over seeds 1 through 5.",
    )
    parser.add_argument(
        "--energy-log",
        type=Path,
        default=ENERGY_LOG_FILE,
        help=(
            "New CSV path for an energy-aware run "
            f"(default: {ENERGY_LOG_FILE.name})."
        ),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_DIR / "week3_energy_comparison",
        help="New directory for comparison CSVs.",
    )
    parser.add_argument(
        "--poisoning-experiment",
        action="store_true",
        help=(
            "Run clean, poisoned-without-defense, and poisoned-with-defense "
            "standard-FedAvg configurations."
        ),
    )
    parser.add_argument(
        "--malicious-client",
        type=int,
        default=3,
        help="One-based client number used for the optional poisoning experiment.",
    )
    parser.add_argument(
        "--poison-rate",
        type=float,
        default=0.30,
        help="Share of malicious-client labels flipped during the poisoning experiment.",
    )
    parser.add_argument(
        "--poisoning-results",
        type=Path,
        default=PROJECT_DIR / "poisoning_round_results.csv",
        help="New CSV path for per-round poisoning experiment results.",
    )
    parser.add_argument(
        "--multi-seed-results",
        type=Path,
        default=PROJECT_DIR / "multi_seed_results.csv",
        help="New CSV path for multi-seed evaluation results.",
    )
    parser.add_argument("--selection-comparison", action="store_true", help="Run standard, energy, balanced over seeds 1-5.")
    parser.add_argument("--selection-comparison-results", type=Path, default=PROJECT_DIR / "selection_comparison_results.csv")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Create a new isolated directory for a live training run.",
    )
    parser.add_argument(
        "--live-log",
        type=Path,
        default=None,
        help="Write live training events to a JSONL file.",
    )
    parser.add_argument(
        "--live-malicious-client",
        type=int,
        default=None,
        help="Optional malicious client for a live run.",
    )
    parser.add_argument(
        "--live-poison-rate",
        type=float,
        default=0.0,
        help="Label-flipping rate for the live run.",
    )
    parser.add_argument(
        "--disable-defense",
        action="store_true",
        help="Disable update defense for a live run.",
    )
    args = parser.parse_args()
    if (args.run_dir is None) != (args.live_log is None):
        parser.error("--run-dir and --live-log must be supplied together.")
    if args.run_dir is not None:
        if not 0.0 <= args.live_poison_rate <= 1.0:
            parser.error("--live-poison-rate must be between 0.0 and 1.0.")

        if args.live_poison_rate > 0 and args.live_malicious_client is None:
            parser.error("A malicious client is required when poisoning is enabled.")

        if args.live_malicious_client is not None:
            if not 1 <= args.live_malicious_client <= NUMBER_OF_CLIENTS:
                parser.error("--live-malicious-client must be between 1 and 5.")
    energy_log_path = args.energy_log.resolve()
    results_dir = args.results_dir.resolve()
    run_dir = None
    live_log_path = None

    if args.run_dir is not None:
        run_dir = args.run_dir.resolve()

        if run_dir.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing run directory: {run_dir}"
            )

        run_dir.mkdir(parents=True)

        live_log_path = (run_dir / args.live_log.name).resolve()

        if live_log_path.parent != run_dir:
            raise ValueError("--live-log must be a filename, not a path.")
        
    poisoning_results_path = args.poisoning_results.resolve()
    multi_seed_results_path = args.multi_seed_results.resolve()
    if args.energy_aware and energy_log_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing energy log: {energy_log_path}. "
            "Choose a new path with --energy-log."
        )
    if args.compare_energy and results_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing results directory: {results_dir}. "
            "Choose a new path with --results-dir."
        )
    if args.poisoning_experiment and poisoning_results_path.exists():
        raise FileExistsError(
            "Refusing to overwrite existing poisoning results: "
            f"{poisoning_results_path}. Choose a new path with "
            "--poisoning-results."
        )
    selection_comparison_results_path = args.selection_comparison_results.resolve()
    if args.multi_seed_evaluation and multi_seed_results_path.exists():
        raise FileExistsError(
            "Refusing to overwrite existing multi-seed results: "
            f"{multi_seed_results_path}. Choose a new path with "
            "--multi-seed-results."
        )

    print("Loading client training data and independent test data...")
    client_data, X_test, y_test = prepare_data()

    print("\nClient training distributions:")
    for client_id, (_, y_client) in enumerate(client_data, start=1):
        print(
            f"Client {client_id}: "
            f"Normal={(y_client == 0).sum()}, "
            f"DDoS={(y_client == 1).sum()}, "
            f"Total={len(y_client)}"
        )

    if args.multi_seed_evaluation:
        multi_seed_rows = []
        for seed in range(1, 6):
            for energy_aware in (False, True):
                result = run_federated_experiment(
                    client_data,
                    X_test,
                    y_test,
                    energy_aware=energy_aware,
                    track_energy=True,
                    seed=seed,
                )
                multi_seed_rows.append(build_multi_seed_result_row(seed, result))
        save_multi_seed_results(multi_seed_rows, multi_seed_results_path)
        return

    if args.selection_comparison:
        import csv
        from collections import Counter
        rows = []
        for seed in range(1, 6):
            for mode in ("standard", "energy", "balanced"):
                result = run_federated_experiment(
                    client_data,
                    X_test,
                    y_test,
                    energy_aware=(mode == "energy"),
                    track_energy=True,
                    selection_mode=mode,
                    seed=seed,
                )
                counts = Counter()
                for r in result["participation_rows"]:
                    if r["Participated"]:
                        counts[r["Client"]] += 1
                client_counts = [counts["client%d" % i] for i in range(1, 6)]
                total = sum(client_counts)
                sq = sum(c*c for c in client_counts)
                jain = (total*total)/(5*sq) if sq else 0.0
                rows.append({
                    "Seed": seed,
                    "Selection_Mode": mode,
                    "Accuracy": result["final_metrics"]["Accuracy"],
                    "Precision": result["final_metrics"]["Precision"],
                    "DDoS_Recall": result["final_metrics"]["Recall"],
                    "F1": result["final_metrics"]["F1_Score"],
                    "FPR": result["final_metrics"]["False_Positive_Rate"],
                    "Total_Simulated_Energy": sum(r["Energy_Used"] for r in result["participation_rows"]),
                    "Client_1": client_counts[0],
                    "Client_2": client_counts[1],
                    "Client_3": client_counts[2],
                    "Client_4": client_counts[3],
                    "Client_5": client_counts[4],
                    "Min_Participation": min(client_counts),
                    "Jain_Fairness_Index": jain,
                    "Defense_Accepted": result["defense_counts"]["accepted"],
                    "Defense_Flagged": result["defense_counts"]["flagged"],
                    "Defense_Reduced": result["defense_counts"]["reduced"],
                    "Defense_Rejected": result["defense_counts"]["rejected"],
                })
        fieldnames = list(rows[0].keys())
        with open(selection_comparison_results_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print("Saved", selection_comparison_results_path)
        for mode in ("standard", "energy", "balanced"):
            mr = [r for r in rows if r["Selection_Mode"] == mode]
            def mean(k): return sum(r[k] for r in mr)/len(mr)
            def std(k):
                m=mean(k); return (sum((r[k]-m)**2 for r in mr)/(len(mr)-1))**0.5
            print()
            print("Mode:", mode)
            print("Accuracy mean/std:", mean("Accuracy"), std("Accuracy"))
            print("DDoS_Recall mean/std:", mean("DDoS_Recall"), std("DDoS_Recall"))
            print("FPR mean/std:", mean("FPR"), std("FPR"))
            print("Total_Simulated_Energy mean/std:", mean("Total_Simulated_Energy"), std("Total_Simulated_Energy"))
            print("Participations:", [mr[0]["Client_%d" % i] for i in range(1,6)])
            print("Jain:", mr[0]["Jain_Fairness_Index"])
        return

    if args.poisoning_experiment:
        if not 1 <= args.malicious_client <= len(client_data):
            raise ValueError("--malicious-client must identify a loaded client.")
        if not 0.0 <= args.poison_rate <= 1.0:
            raise ValueError("--poison-rate must be between 0.0 and 1.0.")

        poisoned_client_data = create_poisoned_client_data(
            client_data,
            args.malicious_client,
            args.poison_rate,
        )
        experiments = [
            (
                "Clean (defense enabled)",
                client_data,
                True,
                0.0,
            ),
            (
                "Poisoned (defense off)",
                poisoned_client_data,
                False,
                args.poison_rate,
            ),
            (
                "Poisoned (defense enabled)",
                poisoned_client_data,
                True,
                args.poison_rate,
            ),
        ]
        poisoning_rows = []
        for configuration, experiment_data, defense_enabled, poison_rate in experiments:
            result = run_federated_experiment(
                experiment_data,
                X_test,
                y_test,
                energy_aware=False,
                track_energy=False,
                defense_enabled=defense_enabled,
                configuration=configuration,
                malicious_client=args.malicious_client,
                poison_rate=poison_rate,
            )
            poisoning_rows.extend(result["poisoning_round_metrics"])
        save_poisoning_round_results(poisoning_rows, poisoning_results_path)
        return

    if args.compare_energy:
        results = [
            run_federated_experiment(
                client_data,
                X_test,
                y_test,
                energy_aware=False,
                track_energy=True,
            ),
            run_federated_experiment(
                client_data,
                X_test,
                y_test,
                energy_aware=True,
                track_energy=True,
            ),
        ]

        save_comparison_results(results, results_dir)
        return

    # Live training run
    if run_dir is not None:
        live_client_data = client_data

        if args.live_poison_rate > 0:
            live_client_data = create_poisoned_client_data(
                client_data,
                args.live_malicious_client,
                args.live_poison_rate,
            )

        with open(live_log_path, "w", encoding="utf-8") as live_log:
            try:
                result = run_federated_experiment(
                    live_client_data,
                    X_test,
                    y_test,
                    energy_aware=(
                        args.energy_aware or args.selection == "energy"
                    ),
                    track_energy=True,
                    selection_mode=args.selection,
                    energy_weight=args.w_energy,
                    data_weight=args.w_data,
                    fairness_weight=args.w_fairness,
                    defense_enabled=not args.disable_defense,
                    malicious_client=args.live_malicious_client,
                    poison_rate=args.live_poison_rate,
                    live_log=live_log,
                    run_id=run_dir.name,
                )
            except Exception as exc:
                write_live_event(
                    live_log,
                    {
                        "event": "error",
                        "message": str(exc),
                    },
                )
                raise

        print("\nLive federated learning run completed.")
        print("Run directory:", run_dir)
        print("Live event log:", live_log_path)
        return

    result = run_federated_experiment(

        client_data,
        X_test,
        y_test,
        energy_aware=args.energy_aware,
        track_energy=args.energy_aware or args.selection in ("energy", "balanced"),
        selection_mode=args.selection,
        energy_weight=args.w_energy if hasattr(args,'w_energy') else 0.4,
        data_weight=args.w_data if hasattr(args,'w_data') else 0.3,
        fairness_weight=args.w_fairness if hasattr(args,'w_fairness') else 0.3,
    )

    print("\nFederated learning completed.")
    print("Training source: CLIENT_DATA")
    print("Evaluation source: data/independent_test.csv")
    print("Clients:", NUMBER_OF_CLIENTS)
    print("Communication rounds:", ROUNDS)
    print("Local epochs:", LOCAL_EPOCHS)

    if args.energy_aware:
        save_energy_round_log(
            result["participation_rows"],
            energy_log_path,
        )
        print("Energy round log:", energy_log_path)


if __name__ == "__main__":
    main()
