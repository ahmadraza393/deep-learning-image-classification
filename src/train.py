def train_model(model, train_ds, val_ds, epochs=10):
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs
    )
    model.save("models/cnn_model.h5")
    return history
