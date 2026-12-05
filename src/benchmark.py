import argparse, time, statistics, requests
import numpy as np

PAYLOAD = {
    "gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No",
    "tenure":12,"PhoneService":"Yes","MultipleLines":"No",
    "InternetService":"DSL","OnlineSecurity":"No","OnlineBackup":"Yes",
    "DeviceProtection":"No","TechSupport":"No","StreamingTV":"No",
    "StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes",
    "PaymentMethod":"Electronic check","MonthlyCharges":75.0,"TotalCharges":900.0
}
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--requests",type=int,default=200)
    parser.add_argument("--url",default="http://127.0.0.1:8000/predict")
    args=parser.parse_args()
    timings=[]
    errors=0
    for _ in range(args.requests):
        start=time.perf_counter()
        try:
            r=requests.post(args.url,json=PAYLOAD,timeout=10)
            if r.status_code != 200: errors += 1
        except requests.RequestException:
            errors += 1
        timings.append((time.perf_counter()-start)*1000)
    print({
        "requests":args.requests,"errors":errors,
        "p50_ms":round(float(np.percentile(timings,50)),3),
        "p95_ms":round(float(np.percentile(timings,95)),3),
        "p99_ms":round(float(np.percentile(timings,99)),3),
        "throughput_requests_per_sec":round(args.requests/(sum(timings)/1000),2)
    })
if __name__=="__main__": main()
