
from django.db import models


class PredictionLog(models.Model):

    prediction_id = models.AutoField(primary_key=True)

    age = models.IntegerField()
    income = models.FloatField()
    transaction_amount = models.FloatField()
    transaction_count = models.IntegerField()
    account_age = models.IntegerField()

    prediction = models.IntegerField()

    fraud_probability = models.FloatField()

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return (
            f"Prediction {self.prediction_id} - "
            f"{'Fraud' if self.prediction == 1 else 'Legitimate'}"
        )
