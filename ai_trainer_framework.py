from abc import ABC, abstractmethod   # required for Abstraction
import random

#  CLASS 1: ModelConfig

class ModelConfig:
   

    def __init__(self, model_name, learning_rate=0.01, epochs=10):
        # INSTANCE ATTRIBUTES — unique to each ModelConfig object
        self.model_name    = model_name
        self.learning_rate = learning_rate
        self.epochs        = epochs

    # MAGIC METHOD (__repr__) — controls how the object is printed
    def __repr__(self):
        return (f"[Config] {self.model_name} | "
                f"lr={self.learning_rate} | "
                f"epochs={self.epochs}")


#  CLASS 2: BaseModel  (Abstract Base Class)

class BaseModel(ABC):
   

    # CLASS ATTRIBUTE — shared by ALL instances across all subclasses
    model_count = 0

    def __init__(self, config: ModelConfig):
        # INSTANCE ATTRIBUTE — each model stores its own config
        # COMPOSITION — BaseModel OWNS the ModelConfig passed to it
        self.config = config
        BaseModel.model_count += 1   # increment shared class counter

    # ABSTRACTION — subclasses MUST override these; direct call raises TypeError
    @abstractmethod
    def train(self, data):
        """Train the model on the provided data."""
        pass

    @abstractmethod
    def evaluate(self, data):
        """Evaluate the model on the provided data."""
        pass


#  CLASS 3: LinearRegressionModel

class LinearRegressionModel(BaseModel):
   
    def __init__(self, learning_rate=0.01, epochs=10):
        # Create the config object (COMPOSITION happens in parent via super)
        config = ModelConfig("LinearRegression", learning_rate, epochs)
        # super() — runs BaseModel.__init__: stores config & increments model_count
        super().__init__(config)

    # METHOD OVERRIDING — concrete implementation of abstract train()
    def train(self, data):
        # INSTANCE METHOD
        print(f"{self.config.model_name}: Training on {len(data)} samples "
              f"for {self.config.epochs} epochs "
              f"(lr={self.config.learning_rate})")

    # METHOD OVERRIDING — evaluates with MSE metric
    def evaluate(self, data):
        # INSTANCE METHOD
        mse = round(random.uniform(0.01, 0.10), 3)
        print(f"{self.config.model_name}: Evaluation MSE = {mse}")


#  CLASS 4: NeuralNetworkModel

class NeuralNetworkModel(BaseModel):
    

    def __init__(self, layers=None, learning_rate=0.001, epochs=20):
        # Create config
        config = ModelConfig("NeuralNetwork", learning_rate, epochs)
        # super() — runs BaseModel.__init__
        super().__init__(config)
        # INSTANCE ATTRIBUTE — extra attribute unique to NeuralNetworkModel
        self.layers = layers if layers is not None else [64, 32, 1]

    # METHOD OVERRIDING — includes layer architecture in output
    def train(self, data):
        # INSTANCE METHOD
        print(f"{self.config.model_name} {self.layers}: Training on {len(data)} samples "
              f"for {self.config.epochs} epochs "
              f"(lr={self.config.learning_rate})")

    # METHOD OVERRIDING — evaluates with Accuracy metric (not MSE)
    def evaluate(self, data):
        # INSTANCE METHOD
        accuracy = round(random.uniform(85.0, 99.0), 1)
        print(f"{self.config.model_name}: Evaluation Accuracy = {accuracy}%")



#  CLASS 5: DataLoader

class DataLoader:

    def __init__(self, dataset: list):
        # INSTANCE ATTRIBUTE
        self.dataset = dataset

    # INSTANCE METHOD
    def get_data(self):
       
        return self.dataset


#  CLASS 6: Trainer

class Trainer:

    def __init__(self, model: BaseModel, loader: DataLoader):
        # AGGREGATION — both objects passed in externally
        self.model  = model    # any BaseModel subclass
        self.loader = loader   # DataLoader passed from outside

    # INSTANCE METHOD — demonstrates POLYMORPHISM
    def run(self):
       
        data = self.loader.get_data()
        print(f"\n--- Training {self.model.config.model_name} ---")
        self.model.train(data)       # POLYMORPHISM: dispatches to correct train()
        self.model.evaluate(data)    # POLYMORPHISM: dispatches to correct evaluate()


#  MAIN — Entry point

if __name__ == "__main__":

    # Create two model instances
    # Each call -> __init__ -> super().__init__() -> model_count += 1
    lr_model = LinearRegressionModel(learning_rate=0.01, epochs=10)
    nn_model = NeuralNetworkModel(layers=[64, 32, 1], learning_rate=0.001, epochs=20)

    # MAGIC METHOD (__repr__) — triggered automatically by print()
    print(lr_model.config)
    print(nn_model.config)

    # CLASS ATTRIBUTE — shared counter across all BaseModel instances
    print(f"Models created: {BaseModel.model_count}")

    # Create DataLoader independently — AGGREGATION
    loader = DataLoader(dataset=[1.2, 3.4, 2.1, 0.8, 4.5])

    # Create Trainers and run the pipeline
    # POLYMORPHISM: same Trainer.run() handles both model types
    trainer1 = Trainer(model=lr_model, loader=loader)
    trainer2 = Trainer(model=nn_model, loader=loader)

    trainer1.run()    # calls LinearRegressionModel.train() + .evaluate()
    trainer2.run()    # calls NeuralNetworkModel.train()    + .evaluate()