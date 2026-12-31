import pickle 

def load_model(name : str):
    with open(f'{name}.pkl', 'rb') as f:
        model = pickle.load(f)

    return model
# todo: abrir el modelo, luego ir a predict_model, importar esta funcion, abrir el modelo alli y hacer las preds