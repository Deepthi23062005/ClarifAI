import argparse

from training import train_federated


def main():
    parser = argparse.ArgumentParser(description="Run local simulated text FedAvg training.")
    parser.add_argument("--data", default="ambiguity_training.csv")
    parser.add_argument("--clients", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--checkpoint", default="federated_ambiguity.pt")
    args = parser.parse_args()
    result = train_federated(
        args.data,
        num_clients=args.clients,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        checkpoint_path=args.checkpoint,
    )
    print({"rounds": result["history"], "checkpoint": args.checkpoint})


if __name__ == "__main__":
    main()
