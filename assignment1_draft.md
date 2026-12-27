# Assignment 1 — Designing an AI Service
## Predictive Maintenance: Prioritising Equipment Inspections

**Course:** Architecture and MLOps  
**Dataset:** AI4I 2020 Predictive Maintenance  
**Status:** Working design draft — team review required; no model or API has been implemented.

### Team and responsibilities

| Team Member | Lead Responsibility |
|---|---|
| Arailym Zhexembay | Design Lead |
| Kairkhan Kanapiyev | Modelling Lead |
| Arman Akshaganov | Deployment Lead |
| Kamila Karbayeva | Monitoring Lead |

Assign one lead for each area: Design, Modelling, Deployment and Monitoring. Confirm consistency with the Week 1 brief before submission.

## A. Decision and measurable constraints

### A1. Decision maker, action and deadline
A maintenance supervisor needs a ranked inspection list for 100 equipment-condition records at 08:00. The supervisor can allocate inspections to the 10 highest-risk records. The usable list must be available by 08:01 (60 seconds after the trigger). The fleet size, schedule and inspection capacity are illustrative deployment assumptions, not properties of the dataset.

### A2. Prediction target, unit and horizon
The binary target is `Machine failure` (0 = no recorded failure, 1 = recorded failure). One prediction concerns one equipment-condition snapshot. The model estimates the probability of a failure label associated with the observed operating condition; it does not claim to predict a future failure 24 hours in advance. The output is used to prioritise inspection, not to autonomously shut down equipment.

### A3. Consequences of errors
A false negative may leave a faulty condition uninspected, with potential downtime, damage and production losses. A false positive may waste a limited inspection slot and technician time. The supervisor retains responsibility for inspection and maintenance actions.

### A4. Workload and delivery constraint
Both alternatives use the same 100 valid equipment snapshots available at 08:00, the same model and the same input cutoff. Both must deliver the complete ranked Top 10 within 60 seconds. Deployment identifiers and timestamps are added by the service; the historical dataset does not identify an actual fleet of 100 machines.

### A5. Evaluation metric, baseline and quality target
Use pooled Recall@10: the number of positive records selected in the top ten across all evaluation groups divided by the total number of positive records across those groups. The proposed offline evaluation uses held-out groups of 100 records to simulate inspection workloads; this is not evidence of performance on real fleet snapshots. Baseline: rank by descending tool wear (break ties deterministically using record order). Target: improve pooled Recall@10 by at least 0.10 absolute (10 percentage points) over the baseline. Confirm the target's feasibility after baseline measurement. The target is a design goal, not an achieved result. Accuracy alone is inappropriate because failure labels are rare. The model and evaluation protocol will be implemented in later weeks.

## B. Data flow and interfaces

### B1. Data source and available inputs

The AI4I 2020 Predictive Maintenance dataset contains 10,000 synthetic industrial-condition observations. Inspection of the supplied CSV found 14 columns, no empty values, 9,661 non-failure labels (96.61%) and 339 failure labels (3.39%). A record represents one operating-condition observation, not a unique dated failure event.

| Source field | Role |
|---|---|
| Type | Input: product-quality category (L, M, H) |
| Air temperature [K] | Input: ambient temperature |
| Process temperature [K] | Input: process temperature |
| Rotational speed [rpm] | Input: rotational speed |
| Torque [Nm] | Input: torque |
| Tool wear [min] | Input: cumulative tool wear |
| Machine failure | Training/evaluation target only |
| UDI, Product ID | Excluded from model features; identifiers |
| TWF, HDF, PWF, OSF, RNF | Excluded: failure-mode indicators may reveal the target |

Failure-mode indicators create data leakage if they are used as predictors because they encode information about failures. The inference service uses only the six specified inputs. In a deployment, machine identifiers and observation timestamps are captured as service metadata.

### B2. Batch inference (scheduled alternative)

The 08:00 schedule triggers a job that reads a frozen sensor-data snapshot, validates the inputs, scores the valid records with the model, ranks scores and publishes the Top 10. The dashboard and the supervisor are outside the AI service boundary. The supervisor decides which checks to assign.

Diagram draft for team review:

```mermaid
flowchart TD
    S["External scheduler: 08:00"] --> J
    D["External sensor snapshot: cutoff 08:00"] --> J
    subgraph AI["AI service boundary"]
        J["Batch job"] --> V{"Validate data"}
        V -->|Valid| M["ML inference"]
        M --> R["Rank probabilities"]
        R --> P["Publish Top 10"]
        V -->|Invalid| E["Flag invalid record; mark list incomplete"]
    end
    P --> H["External maintenance dashboard"]
    E --> H
    H --> U["Maintenance supervisor"]
    U --> A["Assign priority inspections / manual verification"]
```

### B3. Online inference (on-request alternative)

At 08:00, the supervisor requests the assessment of the same frozen snapshot through the dashboard. The dashboard sends 100 single-record API requests sequentially. The service validates each record and returns its prediction to the dashboard. The dashboard aggregates all responses, ranks scores and displays the Top 10. The supervisor assigns inspections.

Diagram draft for team review:

```mermaid
flowchart TD
    U["Maintenance supervisor: request at 08:00"] --> Q["External dashboard request"]
    D["External sensor snapshot: cutoff 08:00"] --> Q
    Q --> API
    subgraph AI["AI service boundary"]
        API["Prediction API"] --> V{"Validate record"}
        V -->|Valid| M["ML inference"]
        M --> P["Prediction response"]
        V -->|Invalid| E["Validation error response"]
    end
    P --> R["External dashboard: collect and rank 100 responses"]
    E --> R
    R --> T["Top 10 list / incomplete status"]
    T --> A["Supervisor assigns inspections / manual verification"]
```

### B4. Data contract

**Example input** (sensor values from the first CSV record; machine ID and timestamp are illustrative metadata):

```json
{
  "machine_id": "M-001",
  "observed_at": "2026-12-28T08:00:00+05:00",
  "type": "M",
  "air_temperature": 298.1,
  "process_temperature": 308.6,
  "rotational_speed": 1551,
  "torque": 42.8,
  "tool_wear": 0
}
```

| Field | Type | Unit / meaning |
|---|---|---|
| machine_id | String | Deployment equipment identifier |
| observed_at | Datetime | ISO 8601 timestamp with offset |
| type | String | L, M or H |
| air_temperature | Float | K |
| process_temperature | Float | K |
| rotational_speed | Integer | rpm |
| torque | Float | N·m |
| tool_wear | Integer | min |

**Example matching output** (illustrative, not model-generated):

```json
{
  "machine_id": "M-001",
  "observed_at": "2026-12-28T08:00:00+05:00",
  "predicted_at": "2026-12-28T08:00:01+05:00",
  "failure_probability": 0.08,
  "predicted_failure": 0,
  "status": "success"
}
```

| Field | Type | Meaning |
|---|---|---|
| machine_id | String | Matches input identifier |
| observed_at | Datetime | Input snapshot timestamp |
| predicted_at | Datetime | Prediction timestamp |
| failure_probability | Float | Score between 0 and 1 |
| predicted_failure | Integer | Illustrative threshold of 0.5; subject to later validation |
| status | String | success or validation_error |

The score 0.08 is only an example of the interface, not an experimental result. Inspection priority is determined by ranked probabilities, not the illustrative classification threshold.

Batch delivery: a ranked table of ten records with scores, identifiers, observation timestamps, publication time and a completeness flag appears in the maintenance dashboard after the job completes. Online delivery: each API call returns a single JSON prediction response; the dashboard aggregates and ranks the responses and displays the same type of list.


### C1. Batch end-to-end timing estimate

| Stage | Estimated seconds |
|---|---:|### B5. Validation, failure response and ownership

All six model features (type, air_temperature, process_temperature, rotational_speed, torque, tool_wear), plus machine_id and observed_at, are required. Before making a prediction, the service checks that type is L, M, or H, numeric values are finite, rotational_speed > 0, tool_wear >= 0, and observed_at is not later than the 08:00 snapshot cutoff.

If a record fails these checks, the service does not produce a risk score or failure label. Instead, it returns status: "validation_error", logs the failure (reason, machine_id, observed_at, and batch ID), excludes the invalid record from the Top 10, and marks the list as "incomplete" with a count of invalid records. A failed or incomplete list must never be silently presented as complete.

Who handles failures: If the error rate exceeds an agreed threshold (to be set during implementation) or a run is missing, monitoring alerts the maintenance supervisor and the Monitoring Lead. The maintenance supervisor handles the operational side (manual checks and requesting corrected data), while the Monitoring Lead investigates the error logs and resolves data or monitoring issues before the next run.

## C. Architecture decision record (ADR)

**Status:** Proposed for team review.

| Read frozen snapshot | 2 |
| Prepare, validate and load model | 3 |
| Score 100 records (100 × 0.04 s) | 4 |
| Rank and publish | 2 |
| **Total** | **11** |

The snapshot is assumed ready at the scheduled trigger, so schedule waiting time for this comparison is zero. Estimated result time: 08:00:11, 49 seconds before the deadline.

### C2. Online end-to-end timing estimate

| Stage | Estimated seconds |
|---|---:|
| Read frozen snapshot | 2 |
| 100 sequential calls (100 × 0.65 s) | 65 |
| Aggregate, rank and publish | 2 |
| **Total** | **69** |

A warm model endpoint is assumed. Each 0.65-second request estimate includes transport, per-record validation and inference. The supervisor requests the list at 08:00, so request waiting time before the trigger is zero. Estimated result time: 08:01:09, 9 seconds after the deadline.

These are planning assumptions, not measurements. Batched scoring is assumed to reduce repeated request overhead. Neither the absolute timings nor the relative speed have been benchmarked; both must be verified using the same model, records and comparable resources in a later load test.

### C3. Data freshness and operational trade-off

Both alternatives use the same 08:00 cutoff, so online inference does not use newer data. At delivery, the batch result is estimated to be 11 seconds old, while the sequential online result is 69 seconds old (assuming observations at the cutoff). Between scheduled runs, however, a batch list can become stale if equipment conditions change. An on-request online service can score a fresh snapshot whenever the supervisor needs an update, but it requires keeping an endpoint available and adds per-request overhead. Actual resource costs and reliability will need testing during implementation.

### C4. Proposed decision and drawback mitigation

Select scheduled batch inference as the initial architecture because the main decision is a daily ranked list and the estimated 11-second runtime meets the 60-second limit, whereas the estimated 69-second sequential online path misses it. Both designs use the same model and evaluation target.

Batch’s main drawback is stale results after the 08:00 run (or silent failures if a job does not finish). To manage this:

Always display observation (observed_at), cutoff (08:00), publication timestamps, and the "incomplete" flag on the dashboard.
Monitor job completion, runtime against the 60-second budget, and validation error rates; alert the maintenance supervisor and Monitoring Lead on any failed, missing, or incomplete run.
Handle urgent sensor anomalies through the existing manual inspection process instead of waiting for the next AI list.

### C5. Measurable reconsideration trigger

If two simultaneous online calls incur no slowdown, the revised estimate is 2 + ceil(100/2) × 0.65 + 2 = 36.5 seconds. Reconsider online inference only if all three conditions are met:
A load test delivers the complete ranked list in ≤ 60 seconds in at least 95% of representative 100-record runs (including queueing, retries, and aggregation).
Error handling matches batch behavior, with no silent failures or dropped responses.
The supervisor confirms a documented need for additional updated lists during the day that justifies the extra endpoint cost and monitoring overhead

## References

AI4I 2020 Predictive Maintenance Dataset. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C  
Dataset page: https://archive.ics.uci.edu/dataset/601/ai4i  
License: CC BY 4.0. Source CSV inspected during assignment preparation.

## Generative AI declaration — complete according to the syllabus

The assignment permits generative AI for concept explanations and exploring alternatives, while requiring the team to produce and take responsibility for its diagrams, analysis and decision. This file is a working scaffold assisted by ChatGPT, not a verified final independent submission. The team must review and adjust it, verify the assumptions and calculations, and attach the required syllabus declaration.

| Student | Tool / date | Purpose and key prompts | Advice used/rejected and verification |
|---|---|---|---|
| Arailym Zhexembay | ChatGPT / 27 Dec 2026 | Explain Assignment 1 step by step; examine provided CSV; explore batch vs online and architecture options | CSV counts checked by reading the supplied file; proposed design assumptions, diagrams and timing estimates require team review. Record actual accepted/rejected advice and independent verification. |
| [Member 2] | [Actual use or no use] | [Complete] | [Complete] |
| [Member 3] | [Actual use or no use] | [Complete] | [Complete] |
| Kamila Karbayeva | Gemini / 27 Dec 2026 | Review Monitoring Lead responsibilities (B5, C3–C5); | Used suggestions to clarify logging fields, stale-data alerts, and the 95% latency trigger; |

## Before submitting

- Confirm the Week 1 brief, team members' official names and four lead responsibilities.
- Team members revise and verify their own diagrams, analysis and architecture decision.
- Check all numeric assumptions, data contract and evaluation target.
- Complete the syllabus AI-use declaration honestly.
- Save the final reviewed document in the Git repository and confirm Mermaid diagrams render.
- Verify instructor access; submit repository URL, full commit hash and document path through the LMS.
