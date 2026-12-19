"""Load test of the deployed scoring service.

Each simulated user sends a compound and a sentence from the training file to POST /api/predict,
waits 1 to 3 seconds, and repeats. The number of users goes up in steps. Every request is written
to a raw CSV file (time, users, source of the answer, latency, success), which analyze.py summarizes.

    pip install locust matplotlib
    # step test: 60 s per step
    STEPS=5,10,20,40,80,160 locust -f deploy/loadtest/locustfile.py --headless --host https://<app>

    # failure test: constant load, the model is switched off after 60 s and on again after 120 s
    FAILURE_TEST=1 STEPS=10 STEP_SECONDS=180 ADMIN_TOKEN=... locust -f ... --headless --host https://<app>

Environment variables: STEPS, STEP_SECONDS (60), SPAWN_RATE, OUT (raw CSV path), DATA (training file),
UNIQUE=1 (make every request different, so that the cache never answers), FAILURE_TEST, ADMIN_TOKEN.
Only test a deployment that you own.
"""
import csv
import itertools
import os
import random
import time

import gevent
import requests
from locust import HttpUser, LoadTestShape, between, events, task

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [int(x) for x in os.environ.get("STEPS", "5,10,20,40,80,160").split(",")]
STEP_SECONDS = int(os.environ.get("STEP_SECONDS", "60"))
UNIQUE = os.environ.get("UNIQUE") == "1"
SPAWN_RATE = float(os.environ.get("SPAWN_RATE", "0"))   # users started per second (default: all at once)
OUT = os.environ.get("OUT", os.path.join(HERE, "results", "requests.csv"))
DATA = os.environ.get("DATA", os.path.join(HERE, "..", "..", "data", "en-nn-train.tsv"))

with open(DATA, encoding="utf-8") as f:
    ROWS = [(r["Compound"], r["Context"]) for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)]
counter = itertools.count()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
out_file = open(OUT, "w", newline="")
writer = csv.writer(out_file)
writer.writerow(["time", "elapsed_s", "users", "source", "reason", "latency_ms", "server_ms", "status", "ok", "instance"])
state = {"start": None, "runner": None}


class Steps(LoadTestShape):
    def tick(self):
        step = int(self.get_run_time() // STEP_SECONDS)
        if step >= len(STEPS):
            return None
        return STEPS[step], SPAWN_RATE or max(STEPS[step], 10)


class Visitor(HttpUser):
    wait_time = between(1, 3)

    @task
    def score(self):
        compound, sentence = random.choice(ROWS)
        if UNIQUE:
            sentence = f"{sentence} (ref {next(counter)})"
        started = time.time()
        source = reason = instance = server_ms = ""
        with self.client.post("/api/predict", json={"compound": compound, "sentence": sentence},
                              name="predict", timeout=30, catch_response=True) as response:
            ok = response.status_code == 200
            if ok:
                try:
                    body = response.json()
                    source, reason, instance = body["source"], body.get("reason") or "", body["instance"]
                    server_ms = body["latency_ms"]
                    ok = 0 <= body["modifier"] <= 5 and 0 <= body["head"] <= 5
                except Exception:
                    ok = False
            if ok:
                response.success()
            else:
                response.failure(f"status {response.status_code}")
            status = response.status_code
        users = state["runner"].user_count if state["runner"] else 0
        writer.writerow([round(started, 3), round(started - state["start"], 2), users, source, reason,
                         round((time.time() - started) * 1000, 1), server_ms, status, int(ok), instance])


def switch_model(host, enabled):
    reply = requests.post(host + "/api/admin/model", json={"enabled": enabled, "minutes": 5},
                          headers={"x-admin-token": os.environ["ADMIN_TOKEN"]}, timeout=30)
    print(f"[{time.time() - state['start']:.0f} s] model enabled={enabled}: {reply.status_code} {reply.text}")


def failure_scenario(host):
    gevent.sleep(STEP_SECONDS / 3)
    switch_model(host, False)
    gevent.sleep(STEP_SECONDS / 3)
    switch_model(host, True)


@events.test_start.add_listener
def on_start(environment, **_):
    state["start"], state["runner"] = time.time(), environment.runner
    if os.environ.get("FAILURE_TEST") == "1":
        gevent.spawn(failure_scenario, environment.host)


@events.test_stop.add_listener
def on_stop(**_):
    out_file.flush()
