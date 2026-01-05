from src.data_preprocessing import load_data
from src.model import build_model
from src.train import train_model
from src.evaluate import evaluate_model

train_ds, val_ds = load_data()

num_classes = len(train_ds.class_names)
model = build_model((224, 224, 3), num_classes)

train_model(model, train_ds, val_ds)
evaluate_model(model, val_ds)
