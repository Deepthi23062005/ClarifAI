import flwr as fl
from model import AmbiguityClassifier,get_parameters
def fit_config(round_no): return {"local_epochs":2,"round":round_no}
if __name__=="__main__":
    model=AmbiguityClassifier()
    strategy=fl.server.strategy.FedAvg(
        fraction_fit=1.0,min_fit_clients=2,min_available_clients=2,
        fraction_evaluate=1.0,min_evaluate_clients=2,
        on_fit_config_fn=fit_config,
        initial_parameters=fl.common.ndarrays_to_parameters(get_parameters(model)))
    fl.server.start_server(server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=5),strategy=strategy)
