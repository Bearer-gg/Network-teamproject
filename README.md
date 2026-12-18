<h1 align="center">CVE-2025-40778 · DNS 캐시 포이즈닝 재현과 ML 기반 IDS</h1>

<p align="center">
  <img src="https://img.shields.io/badge/CVE--2025--40778-BIND9_Cache_Poisoning-b8282c?style=flat-square" alt="CVE-2025-40778">
  <img src="https://img.shields.io/badge/BIND-9.18-0b7a75?style=flat-square" alt="BIND 9.18">
  <img src="https://img.shields.io/badge/Docker_Compose-컨테이너_8개-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker Compose 컨테이너 8개">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/Scapy-패킷_주입-555555?style=flat-square" alt="Scapy">
  <img src="https://img.shields.io/badge/RandomForest-IDS-16a374?style=flat-square&logo=scikitlearn&logoColor=white" alt="RandomForest IDS">
  <img src="https://img.shields.io/badge/DVC-데이터·모델_버전관리-945dd6?style=flat-square" alt="DVC">
</p>

<p align="center">
  <b>정상 트래픽 + 위조 응답 경쟁 → 리졸버 캐시 오염 → 피싱 페이지 → 스니퍼 IDS 탐지 → RandomForest 재학습·배포</b><br>
  취약한 BIND9 리졸버의 DNS 캐시 포이즈닝을 격리망에서 재현하고, 그 공격을 머신러닝 IDS로 탐지하는 보안 실습 환경입니다
</p>

<p align="center">
  <a href="#바로-써-보기"><b>바로 써 보기</b></a> ·
  <a href="#시스템-구성">시스템 구성</a> ·
  <a href="#공격-동작-방식">공격</a> ·
  <a href="#스니퍼-ids">IDS</a> ·
  <a href="#ml-파이프라인">ML 파이프라인</a> ·
  <a href="#탐지-성능">탐지 성능</a>
</p>

> 모든 실행은 **인가된 폐쇄형 실습망 전용**입니다. 공격 대상 도메인(`bank.test` · `external.test`)과 응답은 모두 실습용이며, 승인되지 않은 시스템에 대한 공격 시도는 금지합니다.

---

## 만들게 된 계기

DNS 리졸버는 사용자가 물어본 도메인의 IP를 권한 서버에 되물어 받아 캐시에 담아 둡니다. 공격자는 리졸버가 권한 서버의 답을 기다리는 그 순간, 출처를 속인 위조 응답을 먼저 밀어넣어 캐시를 오염시킬 수 있습니다. 한 번 성공하면 캐시가 만료될 때까지 그 리졸버를 쓰는 모든 사용자가 `bank.test`를 입력해도 공격자의 피싱 서버로 연결됩니다. **CVE-2025-40778**은 BIND9가 권한 밖(out-of-bailiwick) 레코드를 지나치게 느슨하게 캐시에 넣던 문제입니다.

이 저장소는 그 공격을 격리된 Docker 실습망에서 끝까지 재현하고, 같은 트래픽을 **RandomForest 기반 IDS**로 탐지합니다. 세 부분으로 되어 있습니다.

- **공격 실습망** (`teamproject-main/scenario/`): 취약한 리졸버, 권한 DNS 서버, 공격자(Scapy), 정상 트래픽 생성기, 정상/피싱 웹서버를 컨테이너로 띄웁니다.
- **스니퍼 IDS** (`teamproject-main/scenario/sniffer/`): 리졸버로 들어오는 DNS 응답에서 특징을 뽑아 RandomForest 모델과 규칙으로 판정하고, 의심되면 알림을 보냅니다.
- **ML 파이프라인** (`ML_teamproject/`): 실습망에서 모은 pcap으로 모델을 학습하고 버전을 붙여 배포합니다. 라이브 탐지 흐름은 건드리지 않습니다.

---

## 시스템 구성

```mermaid
flowchart LR
    client["client<br/>정상 트래픽 생성기<br/>(dnspython, Zipf 분포)"] -->|질의| resolver
    attacker["attacker<br/>Scapy 위조 응답 주입"] -.->|위조 응답 경쟁| resolver
    resolver["resolver (Victim)<br/>BIND 9.18 · dnssec=no<br/>:10053"]
    resolver -->|bank.test| auth["auth<br/>정상 권한 DNS<br/>:20053"]
    resolver -->|*.external.test| extauth["external-auth<br/>폐쇄망 인터넷 권한 DNS<br/>:30053"]
    resolver -.->|캐시 조회 결과| realweb["real-web<br/>정상 페이지 (Green) :80"]
    resolver -.->|오염 시| fakeweb["fake-web<br/>피싱 페이지 (Red) :80"]
    resolver ==>|리졸버행 DNS 응답 미러| sniffer["sniffer (IDS)<br/>특징 추출 + RandomForest + 규칙"]
    sniffer -->|의심 알림 9999/udp| resolver
```

모든 컨테이너는 `docker-compose.yml`에서 `network_mode: host`로 실행하며, 서로를 포트로 구분합니다. 포트, IP 같은 환경값은 `scenario/.env`로 주입합니다.

| 노드 | 역할 | 포트 | 기술 |
| --- | --- | --- | --- |
| **resolver** | 취약한 DNS 리졸버 (피해자) | `10053` | BIND 9.18, `dnssec-validation no`, UDP 포트 범위 축소 |
| **auth** | `bank.test`의 정상 권한 DNS (지연 주입으로 경쟁 유도) | `20053` | BIND 9.x |
| **external-auth** | `*.external.test`의 폐쇄망 인터넷 권한 DNS | `30053` | BIND 9.x, 존 자동 생성 |
| **attacker** | 위조 DNS 응답 주입 | — | Python 3.11, Scapy (`privileged`) |
| **client** | 정상 DNS 트래픽 생성기 (Zipf 유사 분포) | — | Python 3.11, dnspython |
| **real-web** | 정상 웹 서비스 (Green) | `80` | Nginx |
| **fake-web** | 위조 피싱 서버 (Red) | `80` | Nginx |
| **sniffer** | 실시간 IDS | 알림 `9999/udp` | Python, Scapy, scikit-learn |

> `scenario/README.md`의 그림에는 `172.20.0.0/24` 브리지 네트워크와 고정 IP가 적혀 있지만, 현재 `docker-compose.yml`은 `network_mode: host`를 씁니다. 이 문서는 compose 파일을 기준으로 합니다.

---

## 바로 써 보기

| | 내용 |
| --- | --- |
| 권장 환경 | Ubuntu 서버 1대에 리졸버와 스니퍼를 함께 (둘 다 `network_mode: host`) |
| 필요한 것 | Docker · Docker Compose |
| 설정 | 포트 · IP · 트래픽 파라미터는 `scenario/.env`에서 관리 (실습망 기본값 제공) |

### 1) 실습망 기동

```bash
cd teamproject-main/scenario
docker compose up -d --build        # 컨테이너 8개 빌드 + 실행
docker compose logs -f client       # 정상 트래픽 진행 확인
```

`client`는 기본값으로 워밍업 300초 → 공격 구간 60초 → 쿨다운 300초 동안 초당 약 200개, 모두 약 132,000개의 질의를 폐쇄망 도메인(`*.external.test`, `bank.test`)으로만 보냅니다.

### 2) 리졸버·DNS 체인 확인

```bash
docker exec -it resolver dig @127.0.0.1 -p 10053 bank.test A              # 정상: real-web IP
docker exec -it resolver dig @127.0.0.1 -p 10053 google.external.test A   # 폐쇄망 응답
docker exec -it external-auth named-checkconf /etc/bind/named.conf        # 설정 검증
```

### 3) 공격 실행

로컬 환경은 응답이 너무 빨라 경쟁이 성립하지 않으므로, 권한 서버에 일부러 지연을 넣어 리졸버가 답을 기다리는 창을 넓힙니다.

```bash
docker exec -it auth tc qdisc replace dev eth0 root netem delay 5000ms    # 5초 지연 (5~10초 권장)
docker exec -it resolver rndc flush                                       # 캐시 초기화
docker exec -it attacker python3 attack.py                                # 위조 응답 65,536개 장전 → 발사
docker exec -it resolver dig @127.0.0.1 -p 10053 bank.test                # 질의로 경쟁 트리거
```

`attack.py`는 트랜잭션 ID 전수(0~65535)와 답변 · 권한 · 추가정보(glue) 구역을 섞은 응답 템플릿으로 위조 패킷을 만들어, `dig` 직후 한꺼번에 쏩니다.

### 4) 오염·피싱 확인

```bash
docker exec -it resolver rndc dumpdb -cache
docker exec -it resolver grep "bank.test" /var/cache/bind/named_dump.db   # fake-web IP로 바뀌었는지
curl --resolve bank.test:80:127.0.0.1 http://bank.test                    # Green → Red 전환
```

### 5) IDS와 함께 보기

```bash
docker compose up -d --build resolver sniffer
docker compose logs -f sniffer
# 리졸버 로그에 의심 알림:
#   [IDS ALERT] dns_cache_poisoning_suspected qname=bank.test src_ip=... reason=...
```

탐지 결과는 `data/detections/detection_results.csv`, 알림은 `data/alerts/ids_alerts.jsonl`에 쌓입니다.

---

## 공격 동작 방식

```mermaid
sequenceDiagram
    participant C as client / dig
    participant R as resolver (BIND9)
    participant A as auth (정상, 지연)
    participant X as attacker (Scapy)
    C->>R: bank.test A 질의
    R->>A: 상위 질의 (포워딩)
    Note over A: netem 지연으로 응답 창이 열림
    X-->>R: 위조 응답 폭주 (txid 0~65535, 출처 위장, fake-web IP)
    A-->>R: 정상 응답 (뒤늦게 도착)
    Note over R: 위조 응답이 먼저·일치하면 캐시에 저장
    R-->>C: fake-web IP 반환 (오염)
```

- **출처 위장.** 위조 패킷은 출발 IP를 `auth` 서버로, 포트를 축소된 리졸버 질의 포트로 맞춰 정상 응답처럼 보이게 합니다.
- **트랜잭션 ID 전수.** 리졸버가 어떤 ID를 기다릴지 모르므로 0부터 65535까지 모든 ID의 응답을 미리 만들어 한꺼번에 쏩니다.
- **여러 오염 경로.** 답변만, CNAME 체인, 권한(NS) 레코드, 추가정보 구역의 glue 레코드를 가중치로 섞어, 권한 밖 레코드를 캐시에 밀어넣는 CVE-2025-40778 경로를 자극합니다.
- **경쟁 조건.** 정상 응답이 오기 전에 위조 응답이 먼저 도착하고 질의와 맞아떨어져야 성공하므로, 권한 서버 지연이 성공률의 핵심입니다.

---

## 스니퍼 IDS

```mermaid
flowchart TB
    cap["리졸버행 DNS 응답 캡처"] --> pre["저비용 사전 필터<br/>+ 런타임 샘플링"]
    pre --> feat["특징 추출<br/>(학습과 동일한 계약)"]
    feat --> model["RandomForest<br/>predict / predict_proba"]
    feat --> rules["폴백 규칙 6종"]
    model --> dec{"의심?"}
    rules --> dec
    dec -->|예| alert["터미널 로그 · 탐지 CSV · 리졸버 알림(9999/udp)"]
    dec -->|아니오| drop["통과"]
```

- **모델과 규칙을 함께 씁니다.** 모델이 공격으로 예측하거나 확률이 임계값(기본 0.7)을 넘거나, 규칙이 걸리면 의심으로 표시합니다. 규칙은 같은 `qname+dns_id` 중복 응답, 충돌 응답, 신뢰 권한 IP 밖에서 온 응답, 짧은 구간 응답 폭주, 비정상 RR 개수, 극단 TTL 6종입니다.
- **모델이 없어도 돕니다.** `/models`에서 버전이 가장 높은 `randomforest_vNNNNNN.joblib`을 골라 쓰고, 없으면 규칙만으로 탐지를 이어 갑니다. 모델은 재시작 때만 다시 읽습니다.
- **런타임 샘플링은 부하 조절용입니다.** DNS 응답은 기본 100% 검사하고 질의는 10%만 검사합니다. 네트워크 패킷을 막거나 바꾸지 않고, 분석을 건너뛸지만 정합니다.
- **학습과 같은 특징 계약.** 리졸버가 시작될 때 세션 pcap(`data/captures/dataset_vNNNNNN.pcap`)을 함께 녹화해, 오프라인 학습이 라이브 탐지와 똑같은 특징 정의를 쓰도록 맞춥니다.

---

## ML 파이프라인

Mac 로컬에서 도는 학습 파이프라인(`ML_teamproject/`)이 서버의 pcap을 받아 라벨을 붙이고, 노트북으로 RandomForest를 학습해 버전 붙은 모델을 서버로 돌려보냅니다.

```mermaid
flowchart LR
    pcap["Ubuntu 서버<br/>dataset_vNNNNNN.pcap"] -->|fetch-data| ds["build-dataset<br/>라벨 + features_vNNNNNN.csv"]
    ds -->|train| run["run_vNNNNNN/<br/>joblib · metrics · 실행된 노트북"]
    run -->|deploy-model (확인 후)| deploy["서버 /models/<br/>randomforest_vNNNNNN.joblib"]
    deploy -.->|재시작 시 최고 버전 선택| sniffer["sniffer"]
```

```bash
cd ML_teamproject
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py        # 대화형: pcap 선택 → 라벨 → 학습 → 번들 생성 → (확인 후) 배포
```

- **라벨 규칙.** DNS 응답 한 건이 CSV 한 행이 됩니다. 질의명이나 응답 레코드에 `bank.test`가 있고 레코드 값에 공격 IP가 있으면 공격(`label=1`), 그 밖은 정상(`label=0`)입니다. 규칙은 `pipeline/dataset.py`에 고정됩니다.
- **RandomForest만.** 분류기는 RandomForest로 제한하고, 특징은 스니퍼의 `FEATURE_COLUMNS`에서만 뽑습니다. 패킷 식별자, 타임스탬프, IP, 도메인 같은 메타데이터는 모델 입력에 넣지 않습니다.
- **버전과 재현성.** 데이터셋 버전과 학습 실행 버전을 나눠 관리하고, DVC로 pcap · 특징 CSV · 노트북 · 지표 · 모델을 한 계보로 묶습니다. 서버 접속 정보는 커밋하지 않고 실행 때 넣습니다.
- **안전한 배포.** 배포는 버전을 명시하고 확인을 거쳐야 하며, 같은 이름 파일을 덮어쓰지 않습니다. 새 모델은 스니퍼를 재시작해야 적용됩니다.

---

## 탐지 성능

특징 조합 실험(`ML_teamproject/outputs/feature_experiments/run_v000022`)에서 특징 집합을 바꿔 가며 같은 평가셋(정상 65,780 · 공격 16,445, 임계값 0.3)으로 측정한 결과입니다.

<p align="center">
  <img src="docs/images/metrics.png" alt="특징 조합별 정밀도·재현율·F1 막대그래프" width="90%">
</p>

| 특징 집합 | 특징 수 | 정밀도 | 재현율 | F1 | 오탐률 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 중요도 상위 10개 | 10 | 1.000 | 0.441 | 0.612 | 0.000 |
| + src_port | 39 | 0.963 | 0.745 | 0.840 | 0.007 |
| 핵심 의심 특징 | 22 | 0.920 | 0.791 | 0.851 | 0.017 |
| 축약 특징 | 12 | 0.764 | 1.000 | **0.866** | 0.077 |

- **재현율과 오탐률은 맞바꿈 관계입니다.** 중요도 상위 특징만 쓰면 오탐이 전혀 없는 대신 공격의 44%만 잡고, 축약 특징으로 넓히면 공격을 모두 잡는 대신 정상 100건 중 약 8건을 오탐합니다.
- **F1 기준 최고는 축약 특징 12개(0.866)**이고, 오탐을 더 억제하려면 핵심 의심 특징 22개(F1 0.851, 오탐률 1.7%)가 균형점입니다.
- `src_port` 하나를 더하면 재현율이 0.44에서 0.75로 크게 오릅니다. 축소된 리졸버 질의 포트가 공격 응답을 가르는 강한 신호임을 보여 줍니다.

> 이 수치는 저장소에 담긴 `run_v000022` 실험 결과이며, 세션 단위가 아니라 패킷 행 단위로 나눈 평가라 같은 캡처의 비슷한 패킷이 학습·평가에 함께 들어갈 수 있습니다. 실제 배포 성능은 세션 분리 평가로 다시 확인해야 합니다.

---

## 주의 사항

- **재현을 위한 의도적 약화.** 리졸버의 `dnssec-validation`은 `no`이고 UDP 질의 포트를 좁혀 두었습니다. 실제 서비스 설정이 아니라 실습용입니다.
- **지연이 성공의 핵심.** 컨테이너 내부 통신은 매우 빨라, 권한 서버에 지연(`tc netem`, 5~10초)을 넣지 않으면 경쟁이 성립하지 않습니다.
- **공격 전 캐시 초기화.** 이전 질의 기록이 캐시에 남아 있으면 상위 질의가 발생하지 않아 공격이 작동하지 않습니다. `rndc flush` 후 질의하세요.
- **권한.** `attacker`는 로우 소켓 제작을 위해 `privileged`로, `sniffer`는 `NET_ADMIN` · `NET_RAW`로 실행됩니다. 둘 다 격리망 전용입니다.
- **스니퍼 인터페이스.** compose는 NIC를 `enp0s1`로 가정합니다. 환경이 다르면 `ip route get 8.8.8.8`로 실제 NIC를 확인해 `SNIFFER_INTERFACE`를 맞춥니다.

---

## 저장소 구성

```text
Network-teamproject/
├─ teamproject-main/
│  ├─ scenario/                 # DNS 캐시 포이즈닝 실습망 (docker compose)
│  │  ├─ docker-compose.yml     # 컨테이너 8개 정의 (network_mode: host)
│  │  ├─ resolver/              # 취약한 BIND9 리졸버 + 세션 pcap 녹화
│  │  ├─ auth/ · external-auth/ # 권한 DNS 서버 (bank.test · *.external.test)
│  │  ├─ attacker/              # Scapy 위조 응답 주입 (attack.py · attack3.py)
│  │  ├─ client/                # 정상 트래픽 생성기
│  │  ├─ real-web/ · fake-web/  # 정상(Green) · 피싱(Red) 웹서버
│  │  ├─ sniffer/               # 실시간 IDS (특징 추출 · RF · 규칙 · 알림)
│  │  └─ README.md · howto.md   # 실습망 안내 (이 README가 통합·갱신)
│  ├─ data/                     # captures · detections · alerts
│  ├─ models/                   # 배포된 randomforest_model.joblib
│  └─ ML.md                     # ML 파이프라인 요구사항 명세
└─ ML_teamproject/              # Mac 로컬 학습 파이프라인
   ├─ main.py                   # CLI: fetch-data · build-dataset · train · deploy-model
   ├─ pipeline/                 # 데이터셋 · 특징 · 학습 · 버전 · 전송
   ├─ notebook/                 # 학습 노트북 · 수동 실험 노트북
   ├─ config/ · params.yaml · dvc.yaml   # 하이퍼파라미터 · DVC 계보
   ├─ outputs/feature_experiments/       # 특징 조합 실험 결과 (run_v000022)
   ├─ tests/                    # 특징 호환 · 버전 파싱 · 전송 테스트
   └─ README.md · HOWTO.md · ML.md
```
