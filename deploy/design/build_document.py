"""Fill the design document with the load-test results and write design_document.html.

    python deploy/design/build_document.py
    # then print design_document.html to PDF (for example with Chrome: --headless --print-to-pdf)
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "loadtest", "results")
steps = pd.concat([pd.read_csv(os.path.join(RESULTS, "steps_unique_summary.csv")),
                   pd.read_csv(os.path.join(RESULTS, "step_500_unique_summary.csv"))])
rows = "".join(
    f"<tr{' class=\"hl\"' if r.users in (320, 500) else ''}><td class='n'>{r.users}</td><td class='n'>{r.requests_per_s:.1f}</td>"
    f"<td class='n'>{r.p50_ms:.0f}</td><td class='n'>{r.p95_ms:.0f}</td><td class='n'>{r.p99_ms:.0f}</td>"
    f"<td class='n'>{r['error_%']:.1f}</td><td class='n'>{r['model_%']:.1f}</td><td class='n'>{r['fallback_%']:.1f}</td>"
    f"<td class='n'>{r.instances}</td><td class='n'>{r.model_server_ms:.0f}</td></tr>"
    for _, r in steps.iterrows())

parts = {}
parts["%%INSTANCES%%"] = "up to 51"
parts["%%SUMMARY%%"] = """
<div class="grid">
<div class="box"><b class="big">500 users</b>184 requests per second, 0 failed requests, p95 latency 1.04 s. Largest load we tested.</div>
<div class="box"><b class="big">0 errors</b>in 24,092 test requests, including 60 s with the model switched off.</div>
<div class="box"><b class="big">$0.014</b>cloud cost per 1,000 model answers, against a price of $0.25.</div>
</div>
<p>Service level used in this document: <b>p95 latency of at most 1.5 s measured at the client, and fewer than 1% failed requests.</b> The deployment met it at every load step up to 500 concurrent users. At 320 users 98.6% of the answers came from the model; at 500 users 7.5% were fallback answers, which is the first sign of a limit (section 6).</p>
"""
parts["%%FAILURE%%"] = """
<h3>Failure test</h3>
<p>Twenty users sent requests for three minutes. After 61 s we switched the model off for all instances, after 121 s we switched it on again. Every sentence was new, so the cache could not help.</p>
<figure><img src="../loadtest/results/failure.png" alt="Failure test"><figcaption>Figure 2. Failure test. Top: where the answers came from, in 10-second windows. Bottom: p95 latency at the client.</figcaption></figure>
<table>
<tr><th>Phase</th><th class="n">Requests</th><th class="n">Failed</th><th>Source of the answers</th><th class="n">p95 latency</th></tr>
<tr><td>Model on (0 to 60 s)</td><td class="n">442</td><td class="n">0</td><td>100% model</td><td class="n">0.9 to 1.4 s</td></tr>
<tr><td>Model off (61 to 121 s)</td><td class="n">525</td><td class="n">0</td><td>fallback (one last model answer in the first second)</td><td class="n">0.3 to 0.5 s</td></tr>
<tr><td>Model on again (121 to 180 s)</td><td class="n">453</td><td class="n">0</td><td>model again; 10.7% fallback in the first 10 s, then 100% model</td><td class="n">0.9 to 1.6 s</td></tr>
</table>
<p>No request failed: 1,420 requests, 0 errors, 532 fallback answers. Users kept getting answers, marked as degraded, and they got them faster than before because the table lookup needs no computation. The cost of the outage is quality, not availability. The same path is used in a real outage, when the model file cannot be loaded or the circuit breaker opens.</p>
"""
parts["%%LOADTEST%%"] = f"""
<h2>6. Load test</h2>
<h3>Method</h3>
<ul>
<li>Tool: Locust, run from one laptop in Egypt against <code>https://literallens.vercel.app</code> (region US East). About 0.28 s of every measured latency is network and platform time between the two.</li>
<li>Each simulated user sends a compound and a sentence from the training file to <code>POST /api/predict</code>, waits 1 to 3 seconds, and repeats. A unique reference is added to every sentence, so the cache never answers and <b>every request needs the model</b>. This is the hardest case for the service.</li>
<li>The number of users goes up in steps: 5, 10, 20, 40, 80, 160, 320 (60 s each), and one more step at 500 users (50 s). The first 15 s of a step are left out of its numbers, because the platform is still starting instances.</li>
<li>A request counts as failed if the status is not 200 or the scores are missing or out of range. Fallback answers are not failures; they are counted separately.</li>
<li>Every request is stored in a raw CSV file (22,672 lines for these two runs).</li>
</ul>
<h3>Results</h3>
<table>
<tr><th class="n">Users</th><th class="n">Requests/s</th><th class="n">p50 ms</th><th class="n">p95 ms</th><th class="n">p99 ms</th><th class="n">Failed %</th><th class="n">Model %</th><th class="n">Fallback %</th><th class="n">Instances</th><th class="n">Server ms</th></tr>
{rows}
</table>
<p class="note">Latencies are measured at the client. "Server ms" is the mean time a model answer spent inside the service, including waiting for a free model worker. "Instances" is the number of different instances that answered during the step.</p>
<figure><img src="../loadtest/results/steps_unique.png" alt="Load test"><figcaption>Figure 3. Step test from 5 to 320 users: latency, throughput with the share of failed requests, and source of the answers.</figcaption></figure>
<h3>What the numbers say</h3>
<ul>
<li><b>Maximum concurrent users at p95 of 1.5 s and under 1% failed requests: 500, the largest load we tested.</b> At 500 users the service answered 184 requests per second with a p95 of 1.04 s and no failed request. We did not reach a load at which requests fail.</li>
<li><b>With the stricter condition that fewer than 5% of the answers are fallback answers: 320 users</b> (118 requests per second, p95 1.07 s, 1.4% fallback).</li>
<li>Throughput grew in proportion to the number of users, because the platform kept adding instances: 2 at 5 users, 37 at 320, 51 at 500. One instance carried about 3 to 4 model answers per second.</li>
<li>Latency stopped growing after 40 users. The p95 stayed between 1.03 and 1.12 s from 40 to 500 users. About 0.4 s of it is the model and 0.28 s the network, so a limit of 1.0 s is passed only up to 20 users from our location. A client in the same region as the service would see about 0.28 s less.</li>
<li><b>The first limit is the start of new instances, not the model.</b> A new instance has to download the 271 MB model file before it can use the model. Of the 517 fallback answers in the 500-user run, 481 came from instances whose first download had failed and that were waiting to try again, 18 from instances that were still loading, 17 from load shedding and 1 from a timeout. We did not record the error message of the failed downloads; many instances asking for the same file at the same moment is the likely cause. In the production design the model file is part of the container image, which removes this download.</li>
<li>We stopped at 500 users to stay inside the limits of the free plan. The test used about 24,000 requests in total.</li>
</ul>
"""
parts["%%COST%%"] = """
<h2>7. Cost</h2>
<h3>Cost per 1,000 requests, from the load test</h3>
<p>The prototype ran on a free plan, so its bill is zero. To get a real figure we price the measured work at Google Cloud Run list prices (us-central1, request-based billing, read on 19 December 2026): $0.000024 per vCPU-second, $0.0000025 per GiB-second and $0.40 per million requests.</p>
<table>
<tr><th>Step</th><th class="n">Value</th></tr>
<tr><td>Price of one instance with 2 vCPU and 2 GiB: 2 × 0.000024 + 2 × 0.0000025</td><td class="n">$0.000053 per second</td></tr>
<tr><td>Model answers per instance per second at 500 users (measured)</td><td class="n">3.78</td></tr>
<tr><td>Instance time for 1,000 model answers: 1,000 / 3.78</td><td class="n">265 s</td></tr>
<tr><td>Compute: 265 × 0.000053</td><td class="n">$0.0140</td></tr>
<tr><td>Request fee: 1,000 × 0.40 / 1,000,000</td><td class="n">$0.0004</td></tr>
<tr class="hl"><td>Cloud cost per 1,000 requests answered by the model</td><td class="n">$0.014</td></tr>
<tr><td>Price per 1,000 sentences (Team plan above its quota)</td><td class="n">$0.25</td></tr>
</table>
<p>A request answered from the cache or by the fallback needs a few milliseconds and costs about the request fee only.</p>
<h3>Monthly estimate for the production design</h3>
<table>
<tr><th style="width:38%">Item</th><th>Low traffic: 100,000 requests a month, one region</th><th>Peak plan: 20 million requests a month, 185 requests/s at the busiest moment, two regions</th></tr>
<tr><td>Model service, pay per use ($0.0144 per 1,000)</td><td>$1 (inside the Cloud Run free allowance)</td><td>$202 (14 million model answers, assuming 30% cache hits)</td></tr>
<tr><td>Model service, instances kept running (2 vCPU, 2 GiB, $105 each per month)</td><td>none: scales to zero, the fallback covers the 5 s start</td><td>$420 (2 per region)</td></tr>
<tr><td>API service, instances kept running (1 vCPU, 0.5 GiB, $50 each per month)</td><td>$50 (1)</td><td>$200 (2 per region)</td></tr>
<tr><td>API service, pay per use</td><td>under $1</td><td>$18</td></tr>
<tr><td>Redis cache, 1 GiB Basic ($0.049 per hour)</td><td>$36</td><td>$72 (one per region)</td></tr>
<tr><td>Load balancer ($0.025 per hour, $0.008 per GiB each way)</td><td>$18</td><td>$19</td></tr>
<tr><td>Queue, database, file storage</td><td>under $1</td><td>about $5</td></tr>
<tr class="hl"><td>Total per month</td><td>about $105</td><td>about $935</td></tr>
<tr><td>Per 1,000 requests</td><td>$1.05</td><td>$0.047</td></tr>
</table>
<p class="note">Instances kept running are priced with instance-based billing ($0.000018 per vCPU-second, $0.000002 per GiB-second, 2,628,000 seconds a month). The peak column is an upper estimate: the instances kept running also answer part of the traffic that is priced again under "pay per use". Logging and monitoring are not priced. Prices change; the sources are the public pricing pages of Cloud Run, Memorystore, Cloud Load Balancing, Pub/Sub and Firestore.</p>
<p>At low traffic the bill is almost all fixed cost, and three Team customers cover it. At peak the cost per request falls by a factor of more than twenty.</p>
"""
parts["%%ECONOMICS%%"] = """
<h3>Cost against price</h3>
<p>One request is one compound in one sentence. The measured cloud cost of a model answer is $0.014 per 1,000 requests. The Team plan sells 1,000 sentences for $0.20 inside its quota (49 / 250) and $0.25 above it, so computing takes about 6 to 7% of the price. The fixed costs matter more than the computing: about $105 a month at launch, which three Team customers ($147) cover. At 20 million sentences a month the infrastructure costs about $935, while the same volume sold as eight Business plans brings $2,392 and sold as eighty Team plans brings $3,920.</p>
<p>The load test supports this plan in a simple way. One Team customer with 250,000 sentences a month sends on average one request every ten seconds. The tested 184 requests per second are far more than the first hundred customers would need, and the system reached that rate by adding instances without any change from us.</p>
"""
html = open(os.path.join(HERE, "design_document.template.html"), encoding="utf-8").read()
html = html.replace("One sentence takes about 0.1 s of one CPU core in our deployment, which is fast enough for an interactive answer.",
                    "A sentence takes 0.1 to 0.4 s on a CPU instance in our deployment, which is fast enough for an interactive answer.")
for key, value in parts.items():
    assert key in html, key
    html = html.replace(key, value)
assert "%%" not in html
open(os.path.join(HERE, "design_document.html"), "w", encoding="utf-8").write(html)
print("wrote design_document.html")
