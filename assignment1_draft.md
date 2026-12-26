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

### B5. Validation, failure response and ownership

Required fields must be present. Type must be L, M or H. Values must be finite numbers, rotational speed must be positive and tool wear must be non-negative. The observation timestamp must not be later than the snapshot cutoff. For an invalid record, the service returns an error without producing a risk score, records the validation failure and marks the list incomplete. The dashboard alerts the supervisor, who arranges manual verification and requests corrected data. A failed or incomplete list must not be silently presented as complete.

## C. Architecture decision record (ADR)

**Status:** Proposed for team review.

### C1. Batch end-to-end timing estimate

| Stage | Estimated seconds |
|---|---:|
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

Both alternatives use the same 08:00 cutoff, not newer data for the online alternative. The batch result is estimated to be 11 seconds old at delivery and the online result 69 seconds old, assuming observations at the cutoff. Between scheduled jobs a batch list can become stale; an on-request service can accept a new snapshot when the supervisor needs another assessment. Batch avoids 100 sequential requests and can run compute on a schedule. Online requires endpoint availability and incurs request overhead, but provides greater flexibility. Actual resource costs and reliability will need testing.

### C4. Proposed decision and drawback mitigation

Select scheduled batch inference as the initial architecture because the main decision is a daily ranked list and the 11-second estimate satisfies the 60-second requirement. The sequential online estimate does not. Both use the same model and evaluation target; model quality is not presumed better merely because of the serving architecture.

Batch's primary drawback is stale results after the daily run. Show observation and publication timestamps, monitor job completion and notify the supervisor on failure or incomplete output. Urgent sensor anomalies require the existing manual inspection process rather than waiting for the AI list.

### C5. Measurable reconsideration trigger

If two simultaneous online calls incur no slowdown, the revised estimate is 2 + ceil(100/2) × 0.65 + 2 = 36.5 seconds. Reconsider online if a load test delivers the complete ranked list within 60 seconds in at least 95% of representative 100-record runs and the supervisor requires additional updated lists during the day. Measure end-to-end latency, including all waits, and check error handling before changing architecture.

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
| [Member 4] | [Actual use or no use] | [Complete] | [Complete] |

## Before submitting

- Confirm the Week 1 brief, team members' official names and four lead responsibilities.
- Team members revise and verify their own diagrams, analysis and architecture decision.
- Check all numeric assumptions, data contract and evaluation target.
- Complete the syllabus AI-use declaration honestly.
- Save the final reviewed document in the Git repository and confirm Mermaid diagrams render.
- Verify instructor access; submit repository URL, full commit hash and document path through the LMS.
