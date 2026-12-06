"""Select clients that can afford a training round and retain a reserve."""

from typing import List, Mapping, Optional

from energy_config import (
    CLIENT_CONFIG,
    ENERGY_UNIT,
    MAX_CLIENTS_PER_ROUND,
    MINIMUM_ENERGY_THRESHOLD,
)
from energy_simulator import (
    ClientConfigs,
    EnergyState,
    charge_clients,
    create_energy_state,
    get_round_cost,
)


def select_clients(
    energy_state: Mapping[str, float],
    minimum_energy_threshold: float = MINIMUM_ENERGY_THRESHOLD,
    max_clients: Optional[int] = MAX_CLIENTS_PER_ROUND,
    client_configs: ClientConfigs = CLIENT_CONFIG,
) -> List[str]:
    """Return eligible clients ranked by their available energy.

    A client must cover its estimated round cost and retain the configured
    threshold. Eligibility is recalculated at the start of every round.
    """
    if minimum_energy_threshold < 0:
        raise ValueError("Minimum energy threshold cannot be negative.")
    if max_clients is not None and max_clients < 0:
        raise ValueError("Maximum clients per round cannot be negative.")

    missing_clients = set(client_configs) - set(energy_state)
    if missing_clients:
        raise ValueError(
            "Energy state is missing clients: "
            + ", ".join(sorted(missing_clients))
        )

    eligible = [
        client_id
        for client_id in client_configs
        if energy_state[client_id]
        >= get_round_cost(client_id, client_configs)
        + minimum_energy_threshold
    ]

    # Stable sorting preserves configuration order when energy levels tie.
    eligible.sort(key=lambda client_id: energy_state[client_id], reverse=True)

    if max_clients is not None:
        eligible = eligible[:max_clients]

    return eligible


def main() -> None:
    """Demonstrate selection and energy updates over five rounds."""
    energy_state = create_energy_state()

    for round_number in range(1, 6):
        selected_clients = select_clients(energy_state)
        print(f"\nRound {round_number}")
        print("Selected clients:", selected_clients)

        if not selected_clients:
            print("No eligible clients remain.")
            break

        energy_used = charge_clients(selected_clients, energy_state)
        print(f"Energy used: {sum(energy_used.values()):.2f} {ENERGY_UNIT}")
        print("Remaining energy:")
        for client_id, remaining in energy_state.items():
            print(f"  {client_id}: {remaining:.2f} {ENERGY_UNIT}")


if __name__ == "__main__":
    main()


def select_balanced_clients(
    energy_state,
    round_no,
    total_rounds,
    last_selected_round,
    ddos_counts,
    max_ddos_count,
    energy_weight=0.4,
    data_weight=0.3,
    fairness_weight=0.3,
    minimum_energy_threshold=MINIMUM_ENERGY_THRESHOLD,
    max_clients=MAX_CLIENTS_PER_ROUND,
    client_configs=CLIENT_CONFIG,
    return_scores=False,
):
    eligible = [
        c for c in client_configs
        if energy_state[c]
        >= get_round_cost(c, client_configs) + minimum_energy_threshold
    ]

    eligible = [
        c for c in eligible
        if client_configs[c]["initial_energy"] > 0
        and energy_state[c] / client_configs[c]["initial_energy"] >= 0.10
    ]

    scores = {}

    for c in eligible:
        starting = client_configs[c]["initial_energy"]

        energy_score = energy_state[c] / starting if starting else 0.0
        data_score = (
            ddos_counts.get(c, 0) / max_ddos_count
            if max_ddos_count else 0.0
        )
        fairness_score = (
            1.0
            if last_selected_round.get(c, 0) == 0
            else (round_no - last_selected_round[c]) / round_no
        )

        scores[c] = {
            "energy": energy_score,
            "data": data_score,
            "fairness": fairness_score,
            "total": (
                energy_weight * energy_score
                + data_weight * data_score
                + fairness_weight * fairness_score
            ),
        }

    ordered = sorted(
        eligible,
        key=lambda cid: (
            -scores[cid]["total"],
            int(cid.replace("client", "")),
        ),
    )

    if max_clients is not None:
        ordered = ordered[:max_clients]

    if return_scores:
        return ordered, scores

    return ordered