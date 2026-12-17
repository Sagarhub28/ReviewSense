from fastapi.testclient import TestClient
import src.api.main as api
class FakePredictor:
    def predict(self, texts):
        return [{'sentiment':'positive','confidence':.9,'positive_probability':.9} for _ in texts]

def test_health_and_predict():
    api.predictor=FakePredictor()
    with TestClient(api.app) as client:
        assert client.get('/health').json()['model_loaded'] is True
        assert client.post('/predict',json={'text':'nice'}).json()['sentiment']=='positive'

def test_batch_and_validation():
    api.predictor=FakePredictor()
    with TestClient(api.app) as client:
        assert client.post('/batch_predict',json={'texts':['a','b']}).json()['count']==2
        assert client.post('/predict',json={'text':''}).status_code==422
