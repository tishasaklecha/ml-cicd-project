from model.train_model import model

def test_model_positive_slope():
    assert model.coef_[0] > 0
