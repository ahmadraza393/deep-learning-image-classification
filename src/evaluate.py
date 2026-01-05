def evaluate_model(model, val_ds):
    loss, accuracy = model.evaluate(val_ds)
    print(f"Validation Accuracy: {accuracy:.4f}")
