# Requirements Document

## Introduction

This feature adds live packet capture and network flow monitoring to the existing Network Intrusion Detection System (NIDS). The existing system processes the CIC-IDS2017 dataset offline using Preprocessor, Feature_Engineer, Classifier, Rule_Engine, and Alert_Manager components, with a Streamlit dashboard for visualisation. The new `src/live/` module captures real packets from a local network interface on Windows (via Npcap/Scapy), aggregates them into bidirectional network flows in memory, computes flow-level statistics, applies the existing Rule_Engine rules, and displays live flow state in the terminal. It is kept strictly isolated from the existing pipeline — no trained models, existing datasets, processed data, or dashboard pages are modified.

The existing 69-feature CIC-IDS2017 flow record format is documented in this spec for reference because full ML compatibility requires a dedicated feature extraction engine. The live capture baseline therefore limits itself to the subset of features computable from raw packet metadata alone and explicitly defers classification to a future phase once feature parity is confirmed.

## Glossary

- **Packet_Capturer**: The component responsible for opening a network interface and reading raw packets using Scapy on Windows (requires Npcap).
- **Flow_Tracker**: The in-memory component that aggregates captured packets into bidirectional flows, computes per-flow statistics, and enforces memory limits.
- **Live_Rule_Engine**: A thin wrapper that applies the existing `Rule_Engine.apply_rules` method to the current snapshot of live flows, producing rule alerts without touching the trained ML models.
- **Live_Monitor**: The top-level orchestrator that owns Packet_Capturer, Flow_Tracker, and Live_Rule_Engine, drives the capture loop, and renders terminal output.
- **Bidirectional Flow**: A network flow identified by the 5-tuple (source IP, destination IP, source port, destination port, protocol) where packets in both directions are tracked under a single key (the tuple is normalised so the smaller IP:port pair is always "forward").
- **Flow Key**: The normalised 5-tuple used to identify a Bidirectional Flow: `(min_ip, max_ip, min_port, max_port, protocol)` — a deterministic canonical form.
- **Flow Record**: A dict-like object holding per-flow statistics (packet counts, byte counts, duration, flag counts, IAT values, etc.) that can be serialised to a pandas DataFrame row.
- **Flow Snapshot**: A pandas DataFrame produced by Flow_Tracker at any point in time, containing one row per active flow, using the same column names as the CIC-IDS2017 feature set where the values are computable from packet metadata.
- **CIC-IDS2017 Features**: The 69 numeric columns in `X_processed.csv` expected by the trained models. Listed in full in Requirement 1.
- **Live-Computable Features**: The subset of CIC-IDS2017 features that can be computed from packet headers (IP, TCP, UDP) without payload inspection: approximately 45–50 of the 69.
- **Npcap**: The Windows packet capture driver required by Scapy for raw packet access. Requires installation and, on most Windows configurations, administrator privileges.
- **Scapy**: The Python library used for packet capture (`scapy.all.sniff`). Not present in the existing `requirements.txt` and must be added.
- **Stop_Event**: A `threading.Event` that signals the capture loop to terminate cleanly.
- **Flow_Timeout**: The configurable duration in seconds after which a flow with no new packets is considered complete and eligible for eviction from memory (default: 120 s).
- **Max_Flows**: The configurable upper bound on the number of active flows held in memory at any time (default: 10 000). When exceeded, the oldest flows by last-seen time are evicted.
- **Terminal_Renderer**: The sub-component of Live_Monitor that formats and prints flow statistics to stdout at a configurable refresh interval.

---

## Requirements

### Requirement 1: CIC-IDS2017 Feature Set Documentation

**User Story:** As a developer, I want a canonical, ordered list of the 69 CIC-IDS2017 features expected by the trained models, so that future work can verify ML compatibility and avoid feeding incorrect feature vectors to the models.

#### Acceptance Criteria

1. THE Live_Monitor SHALL document the following 69 features in the exact column order expected by trained models (derived from `data/processed_friday/X_processed.csv`):
   `Source Port, Protocol, Flow Duration, Total Fwd Packets, Total Backward Packets, Total Length of Fwd Packets, Total Length of Bwd Packets, Fwd Packet Length Max, Fwd Packet Length Min, Fwd Packet Length Mean, Fwd Packet Length Std, Bwd Packet Length Max, Bwd Packet Length Min, Bwd Packet Length Mean, Bwd Packet Length Std, Flow Bytes/s, Flow Packets/s, Flow IAT Mean, Flow IAT Std, Flow IAT Max, Flow IAT Min, Fwd IAT Total, Fwd IAT Mean, Fwd IAT Std, Fwd IAT Max, Fwd IAT Min, Bwd IAT Total, Bwd IAT Mean, Bwd IAT Std, Bwd IAT Max, Bwd IAT Min, Fwd PSH Flags, Fwd Header Length, Bwd Header Length, Fwd Packets/s, Bwd Packets/s, Min Packet Length, Max Packet Length, Packet Length Mean, Packet Length Std, Packet Length Variance, FIN Flag Count, SYN Flag Count, RST Flag Count, PSH Flag Count, ACK Flag Count, URG Flag Count, ECE Flag Count, Down/Up Ratio, Average Packet Size, Avg Fwd Segment Size, Avg Bwd Segment Size, Fwd Header Length.1, Subflow Fwd Packets, Subflow Fwd Bytes, Subflow Bwd Packets, Subflow Bwd Bytes, Init_Win_bytes_forward, Init_Win_bytes_backward, act_data_pkt_fwd, min_seg_size_forward, Active Mean, Active Std, Active Max, Active Min, Idle Mean, Idle Std, Idle Max, Idle Min`.
2. THE Live_Monitor SHALL define a constant `LIVE_COMPUTABLE_FEATURES` listing the subset of the 69 features that can be derived from IP/TCP/UDP packet headers alone (without payload inspection), where each entry in the list matches a feature name exactly as it appears in criterion 1.
3. THE Live_Monitor SHALL define a constant `DEFERRED_FEATURES` listing the remaining features from criterion 1 that require payload data, sub-flow tracking, or TCP state machine reconstruction, where `LIVE_COMPUTABLE_FEATURES` and `DEFERRED_FEATURES` together contain all 69 features with no duplicates and no omissions.
4. THE Live_Monitor SHALL NOT feed any feature vector to the trained models in `models_friday/` until a dedicated feature extraction engine providing all 69 features has been validated, where "validated" means the engine has been verified to produce a feature vector whose column count equals 69 and whose column names match criterion 1 exactly, in the same order.

---

### Requirement 2: Packet Capturer

**User Story:** As a network operator, I want to capture live packets from a selected local interface, so that I have a stream of raw packet data to aggregate into flows.

#### Acceptance Criteria

1. THE Packet_Capturer SHALL accept an interface name string at construction time, validate that the name exists in the list of available interfaces, and open that interface for packet capture using Scapy's `sniff` function.
2. WHEN the user does not supply an interface name, THE Packet_Capturer SHALL enumerate available interfaces using Scapy and prompt the user to select one by entering a number between 1 and the total interface count.
3. IF no network interfaces are available on the host, THEN THE Packet_Capturer SHALL raise a `RuntimeError` with a message indicating that no capturable interfaces were found.
4. THE Packet_Capturer SHALL capture only IP packets (IPv4); non-IP frames SHALL be silently discarded.
5. THE Packet_Capturer SHALL NOT capture packet payload contents; only IP, TCP, UDP, and ICMP header fields SHALL be read.
6. IF Npcap is not installed on the host, THEN THE Packet_Capturer SHALL raise a `RuntimeError` with a message instructing the user to install Npcap from `https://npcap.com`.
7. IF the capture operation fails due to insufficient privileges, THEN THE Packet_Capturer SHALL raise a `RuntimeError` with a message instructing the user to re-run the script as Administrator.
8. WHEN a specified interface name does not exist in the list of available interfaces, THE Packet_Capturer SHALL raise a `ValueError` that includes the list of available interface names.
9. WHEN the Packet_Capturer receives a packet from the network interface, THE Packet_Capturer SHALL invoke the caller-supplied callback function with that packet within 500 ms of receipt.
10. IF the caller-supplied callback function raises an exception, THEN THE Packet_Capturer SHALL log the exception and continue capturing subsequent packets without halting.
11. WHEN the Stop_Event is set, THE Packet_Capturer SHALL cease accepting new packets and return from the capture loop within 2 seconds of the Stop_Event being set.

---

### Requirement 3: Flow Tracker

**User Story:** As a network operator, I want captured packets aggregated into bidirectional flows with accurate statistics, so that I can analyse traffic patterns and feed the Rule_Engine.

#### Acceptance Criteria

1. THE Flow_Tracker SHALL identify each flow by a canonical Flow Key: the 5-tuple `(min(src_ip, dst_ip), max(src_ip, dst_ip), min(src_port, dst_port), max(src_port, dst_port), protocol)`, ensuring bidirectionality.
2. WHEN a packet belongs to an existing flow, THE Flow_Tracker SHALL update that flow's statistics without creating a duplicate entry.
3. WHEN a packet does not match any existing flow, THE Flow_Tracker SHALL create a new Flow Record initialised with the packet's metadata; the direction of that first packet SHALL be recorded as the forward direction, and all subsequent packets whose source IP and source port match that first packet's source IP and source port SHALL be counted as forward; all other packets in the same flow SHALL be counted as backward.
4. THE Flow_Tracker SHALL track the following per-flow statistics for each active flow:
   - Forward packet count and total byte count (packets whose src IP:port matches the flow's originating direction).
   - Backward packet count and total byte count.
   - Per-direction packet length max, min, running mean, and running standard deviation.
   - Per-direction inter-arrival time (IAT) values: total, mean, standard deviation, max, and min.
   - Flow-level IAT values: mean, standard deviation, max, and min across all packets.
   - TCP flag counts: FIN, SYN, RST, PSH, ACK, URG, ECE (forward PSH count tracked separately).
   - Forward and backward header lengths (sum of IP + TCP/UDP header bytes, per direction).
   - Flow start timestamp and last-seen timestamp (as `datetime` objects in UTC).
5. THE Flow_Tracker SHALL compute `Flow Duration` as the elapsed microseconds between the first and last packet timestamps of the flow.
6. THE Flow_Tracker SHALL compute `Flow Bytes/s` and `Flow Packets/s` from total bytes, total packets, and Flow Duration.
7. IF Flow Duration is zero, THEN THE Flow_Tracker SHALL report `Flow Bytes/s` and `Flow Packets/s` as 0.0.
8. WHEN a flow's last-seen timestamp is older than Flow_Timeout seconds, THE Flow_Tracker SHALL mark it as expired; Flow_Timeout SHALL be a configurable integer in the range 1 to 3600 seconds inclusive, with a default value of 120 seconds; expired flows SHALL be excluded from the live snapshot but retained in a completed-flows buffer for the current session.
9. WHEN the number of active flows exceeds Max_Flows, THE Flow_Tracker SHALL evict the flows with the oldest last-seen timestamps until the count is at or below Max_Flows, logging the eviction count at WARNING level; Max_Flows SHALL be a configurable integer in the range 1 to 1,000,000 inclusive, with a default value of 100,000.
10. THE Flow_Tracker SHALL expose a `snapshot()` method that returns a pandas DataFrame where each row is a Flow Record and column names match the CIC-IDS2017 feature names for all features computable from per-packet data alone (packet counts, byte counts, IATs, flag counts, header lengths, flow duration, and derived rates); features that require full post-flow aggregation unavailable during live capture (including Init_Win_bytes_forward, Init_Win_bytes_backward, act_data_pkt_fwd, min_seg_size_forward, Active Mean/Std/Max/Min, Idle Mean/Std/Max/Min, and subflow statistics) SHALL be absent from the DataFrame.
11. IF `snapshot()` is called when there are no active flows, THEN THE Flow_Tracker SHALL return an empty DataFrame containing all computable-feature columns defined in criterion 10 with zero rows.
12. WHEN `snapshot()` is called, THE Flow_Tracker SHALL return a copy of the current state; subsequent packet arrivals SHALL NOT mutate the returned DataFrame.
13. THE Flow_Tracker SHALL guarantee that a `snapshot()` call concurrent with one or more packet-arrival updates returns a DataFrame in which every row reflects a complete, internally consistent set of statistics for that flow (no row shall contain a mix of statistics from before and after a single packet update).

---

### Requirement 4: Live Rule Engine Integration

**User Story:** As a network operator, I want rule-based threat detection applied to live flows, so that I can receive immediate alerts for threshold violations without waiting for ML classification.

#### Acceptance Criteria

1. WHEN `Live_Rule_Engine.analyze` is called with a Flow Snapshot DataFrame, THE Live_Rule_Engine SHALL pass that DataFrame to `Rule_Engine.apply_rules` and return its result.
2. WHEN the Flow Snapshot does not contain one or more columns listed in `config.RULE_ENGINE_COLUMNS`, THE Live_Rule_Engine SHALL construct a working copy of the snapshot with the missing columns filled with numeric zero (0.0), pass the working copy to `Rule_Engine.apply_rules`, and log a WARNING that lists every substituted column name; THE Live_Rule_Engine SHALL NOT modify the original Flow Snapshot DataFrame passed by the caller.
3. THE Live_Rule_Engine SHALL return a DataFrame that preserves every row, every column, and the index of the input snapshot, with exactly one column appended named `rule_alert` containing string labels identical to those produced by `Rule_Engine`; IF the input snapshot contains zero rows, THE Live_Rule_Engine SHALL return a zero-row DataFrame with a `rule_alert` column of object dtype; IF the input snapshot already contains a `rule_alert` column, THE Live_Rule_Engine SHALL overwrite it with the newly computed labels.
4. THE Live_Rule_Engine SHALL NOT modify the existing `src/detection/rule_engine.py` file.
5. THE Live_Rule_Engine SHALL NOT modify any trained model files in `models_friday/`.
6. THE Live_Rule_Engine SHALL NOT write to `data/processed/`, `data/raw/`, or `reports/`.

---

### Requirement 5: Live Monitor Orchestrator

**User Story:** As a network operator, I want a single runnable entry point that coordinates capture, flow tracking, and rule-based alerting, so that I can start live monitoring with one command.

#### Acceptance Criteria

1. THE Live_Monitor SHALL accept the following optional command-line arguments: `--interface` (string, interface name), `--refresh` (float, terminal refresh interval in seconds, default 2.0), `--timeout` (int, Flow_Timeout in seconds, default 120), `--max-flows` (int, Max_Flows, default 10 000).
2. WHEN `--interface` is not provided and at least one network interface is available, THE Live_Monitor SHALL enumerate available interfaces and prompt the user to select one by entering its list index before starting capture.
3. IF `--interface` is not provided and no network interfaces are available, THEN THE Live_Monitor SHALL print an error message to stderr indicating no interfaces were found and exit with code 1.
4. IF any of `--refresh` is less than or equal to 0, `--timeout` is less than or equal to 0, or `--max-flows` is less than or equal to 0, THEN THE Live_Monitor SHALL print an error message to stderr indicating which argument is invalid and exit with code 2.
5. WHEN Live_Monitor starts successfully, THE Live_Monitor SHALL print a startup banner that includes the selected interface name, the Python version, the Scapy version, and a reminder that Npcap and administrator privileges are required on Windows.
6. WHEN Live_Monitor starts successfully, THE Live_Monitor SHALL start the packet capture in a background thread and render a flow statistics table in the main thread once every `--refresh` seconds, where each table row contains source IP, destination IP, protocol, packet count, total bytes, and flow duration in seconds, and the table displays at most 20 rows ordered by descending packet count.
7. WHEN the user presses Ctrl+C, THE Live_Monitor SHALL set the Stop_Event, wait for the capture thread to join with a maximum wait of 5 seconds, print a one-line summary showing total flows observed and total packets captured, and exit with code 0.
8. IF the capture thread raises an unhandled exception, THEN THE Live_Monitor SHALL catch it, print the exception message to stderr, set the Stop_Event, and exit with code 1.
9. THE Live_Monitor SHALL be runnable as `python -m src.live.monitor` from the workspace root.
10. THE Live_Monitor SHALL NOT import or call any function from `src/preprocessing/`, `src/detection/classifier.py`, `src/detection/alert_manager.py`, or `src/dashboard/`.

---

### Requirement 6: Terminal Output Display

**User Story:** As a network operator, I want clear, readable terminal output showing current flow counts and rule alerts, so that I can monitor network activity without opening a separate dashboard.

#### Acceptance Criteria

1. WHEN a refresh cycle begins, THE Terminal_Renderer SHALL clear the terminal screen before rendering new output.
2. THE Terminal_Renderer SHALL display a summary line containing: total active flows (integer count), total packets captured (integer count), total bytes captured (integer count), and elapsed time since capture started expressed in whole seconds.
3. THE Terminal_Renderer SHALL display a table of at most the top 20 flows ranked by packet count in descending order, where each row includes: Flow Key formatted as `src_ip:src_port → dst_ip:dst_port / protocol`, packet count, byte count, flow duration in whole seconds, and the `rule_alert` label.
4. WHEN any flow in the current snapshot has a `rule_alert` value other than `"Normal"`, THE Terminal_Renderer SHALL render those flows in a dedicated section labeled `"ALERTS"` positioned below the main flow table, with each alert row prefixed by `[ALERT]`.
5. WHEN the total active flow count is zero, THE Terminal_Renderer SHALL display the message `"Waiting for packets on interface <name>..."` where `<name>` is the configured capture interface name, along with the elapsed time in whole seconds, and SHALL NOT render the flow table or alerts section.
6. IF any field value in a flow row contains a character outside the printable ASCII range (code points 32–126), THEN THE Terminal_Renderer SHALL replace each such character with `"?"` and SHALL NOT raise an exception.
7. WHEN the number of active flows exceeds 20, THE Terminal_Renderer SHALL display a footer line indicating the total number of flows not shown, in the format `"... and <N> more flows"`.

---

### Requirement 7: Memory Safety and Resource Management

**User Story:** As a network operator, I want the live monitor to run for extended periods without exhausting memory, so that I can leave it running unattended.

#### Acceptance Criteria

1. WHEN a new flow is inserted and the number of tracked flows equals Max_Flows, THE Flow_Tracker SHALL evict the least-recently-updated flow before inserting the new flow.
2. THE Flow_Tracker SHALL evict all flows whose last-updated timestamp is older than Flow_Timeout seconds on every call to `snapshot()` and at intervals not exceeding 60 seconds during active capture.
3. IF the number of entries in the Flow_Tracker's internal flow dictionary exceeds 2 × Max_Flows, THEN THE Flow_Tracker SHALL evict flows by least-recently-updated order until the entry count is at or below Max_Flows.
4. IF the number of entries in the Flow_Tracker's internal flow dictionary exceeds 2 × Max_Flows, THEN THE Flow_Tracker SHALL emit a WARNING-level log message indicating the entry count at the time of the emergency eviction.
5. THE Packet_Capturer SHALL NOT buffer captured packets in memory beyond what is required for a single callback invocation; each packet SHALL be processed and discarded immediately after the callback returns.
6. THE Live_Monitor SHALL NOT retain a history of all captured packets; only per-flow statistics SHALL be retained.
7. THE Flow_Tracker SHALL accept Max_Flows as a configurable integer parameter with a default value of 50,000 and SHALL accept Flow_Timeout as a configurable integer parameter measured in seconds with a default value of 120.

---

### Requirement 8: Windows Compatibility and Installation

**User Story:** As a network operator on Windows, I want clear guidance and automatic checks for required dependencies, so that I can get the live monitor running without debugging cryptic errors.

#### Acceptance Criteria

1. IF the `scapy` package is not importable at startup, THEN THE Live_Monitor SHALL print a message indicating that Scapy is not installed and providing the command to install it, then exit with code 1.
2. WHEN THE Live_Monitor starts on a Windows platform, THE Live_Monitor SHALL print a notice, exactly once per process invocation, stating that Npcap must be installed and that the script must be run as Administrator for packet capture.
3. THE Live_Monitor SHALL declare `scapy` with a minimum version of 2.5.0 as a dependency in `requirements.txt`.
4. IF Scapy raises a `PermissionError` or `OSError` during interface initialisation, THEN THE Live_Monitor SHALL print a message that includes both instructions to run the script as Administrator and instructions to verify that Npcap is installed, then exit with code 1.
5. WHEN THE Live_Monitor exits due to a missing dependency or a permission error, THE Live_Monitor SHALL exit with code 1 and no unhandled exception stack trace visible to the user.

---

### Requirement 9: Isolation from Existing Pipeline

**User Story:** As a developer, I want the live monitoring module to be fully isolated from the existing pipeline, so that it cannot corrupt trained models, processed data, experimental results, or existing tests.

#### Acceptance Criteria

1. THE Live_Monitor SHALL be entirely contained within a new `src/live/` package; no existing file outside `src/live/` and `requirements.txt` SHALL be modified, including `conftest.py`, `pytest.ini`, and all files under `src/` outside `src/live/`.
2. THE Live_Monitor SHALL NOT write to `data/raw/`, `data/processed/`, `models/`, `models_friday/`, `reports/`, or `reports_friday/`.
3. THE Live_Monitor SHALL NOT call `Preprocessor.load_data`, `Feature_Engineer.engineer_features`, `Classifier.train_and_evaluate`, or `Alert_Manager.generate_alerts`.
4. THE Live_Monitor SHALL NOT load, open, or import any file from `models_friday/`, including classifier files, scaler files, and encoder files.
5. THE Live_Rule_Engine MAY import and instantiate `Rule_Engine` from `src/detection/rule_engine.py`; it SHALL only invoke methods that return results without modifying `Rule_Engine`'s internal state or writing to any file, and it SHALL NOT modify `src/detection/rule_engine.py`.
6. THE Live_Monitor SHALL NOT cause any previously passing test in the existing test suite to fail; all tests that passed before the `src/live/` package was added SHALL continue to pass after it is added.
7. THE Live_Monitor SHALL NOT add new Streamlit pages to `src/dashboard/app.py` as part of this feature; dashboard integration is explicitly deferred.

---

### Requirement 10: Configuration

**User Story:** As a developer, I want all numeric thresholds and defaults for live monitoring defined in one place, so that they can be tuned without searching through implementation code.

#### Acceptance Criteria

1. THE Live_Monitor SHALL define a `src/live/live_config.py` file containing all configurable constants for the live monitoring module.
2. THE `live_config.py` file SHALL define the following constants with the specified types, default values, and valid ranges: `DEFAULT_REFRESH_INTERVAL` (float, seconds; default: 1.0; valid range: 0.1–60.0), `DEFAULT_FLOW_TIMEOUT` (int, seconds; default: 120; valid range: 1–3600), `DEFAULT_MAX_FLOWS` (int; default: 10000; valid range: 1–1000000), `EVICTION_PERIOD_SECONDS` (int; default: 30; valid range: 1–3600), `CAPTURE_STOP_TIMEOUT_SECONDS` (int; default: 5; valid range: 1–60).
3. THE `live_config.py` file SHALL NOT import from or modify `src/config.py`; the two config files SHALL coexist independently.
4. IF input data presented to the Live_Rule_Engine is missing one or more columns required by the Rule_Engine, THEN THE Live_Rule_Engine SHALL substitute the missing column values with zero, using the column list sourced from `src.config.RULE_ENGINE_COLUMNS`.
5. IF `src.config.RULE_ENGINE_COLUMNS` cannot be imported at module load time, THEN THE Live_Rule_Engine SHALL raise an error indicating the missing dependency and halt initialisation without entering a partially configured state.
