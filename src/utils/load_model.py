import pickle 

def load_model(name : str):
    with open(f'{name}.pkl', 'rb') as f:
        model = pickle.load(f)

    return model