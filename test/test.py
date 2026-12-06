from home/sandeep/Projects/AutoMLOps/monitoring.models import PredictionLog

for log in PredictionLog.objects.all():
    print(
        log.prediction_id,
        log.prediction,
        log.fraud_probability,
        log.transaction_amount,
        log.created_at
    )
