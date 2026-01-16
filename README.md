# Microsoft Agent Framework Lab 패키지 분석

> **분석 대상**: `agent-framework/python/packages/lab`  
> **분석 일자**: 2026년 1월 16일  
> **패키지 버전**: `agent-framework-lab` v1.0.0b260114 (Beta)

---

## 📌 개요

`agent-framework-lab`은 **Microsoft Agent Framework 위에 구축된 실험용·벤치마크용·RL 트레이닝용 확장 모듈 패키지**입니다. 프로덕션용이 아닌 **연구·실험·벤치마크** 목적으로 설계되었으며, API 변경 및 Deprecation 가능성이 있습니다.

### 주요 특징
- **모듈식 설계**: gaia, lightning, tau2 세 개의 독립 모듈
- **선택적 설치**: extras를 통해 필요한 모듈만 설치 가능
- **실험 환경**: 프로덕션 안정성보다 연구 유연성 우선

### 설치 방법
```bash
# GAIA 벤치마크만
pip install "agent-framework-lab[gaia]"

# Lightning RL 트레이닝만
pip install "agent-framework-lab[lightning]"

# TAU2 벤치마크만
pip install "agent-framework-lab[tau2]"

# 전체 설치
pip install "agent-framework-lab[gaia,lightning,tau2]"
```

---

## 🧪 모듈 1: GAIA (General AI Assistant Benchmark)

### 목적
일반 어시스턴트·툴 사용 에이전트를 **GAIA 벤치마크**로 자동 평가

### 핵심 구성요소

#### 주요 클래스 (`gaia.py`, 668 lines)
```python
from agent_framework.lab.gaia import (
    GAIA,                    # 벤치마크 러너
    Task,                    # 벤치마크 태스크
    Prediction,              # 에이전트 예측 결과
    Evaluation,              # 평가 결과
    TaskResult,              # 완전한 태스크 결과
    GAIATelemetryConfig,     # OpenTelemetry 설정
    gaia_scorer,             # Official GAIA scoring function
)
```

#### 주요 기능
1. **자동 데이터 다운로드**
   - HuggingFace Hub에서 GAIA 데이터셋 자동 다운로드
   - Parquet/JSONL 포맷 모두 지원
   - Validation split 우선 사용 (정답 레이블 포함)

2. **유연한 실행 옵션**
   ```python
   runner = GAIA(telemetry_config=telemetry_config)
   results = await runner.run(
       run_task,
       level=1,              # GAIA 레벨 (1, 2, 3)
       max_n=5,             # 태스크 수 제한
       parallel=2,          # 병렬 실행 수
       timeout=120,         # 태스크당 타임아웃 (초)
       out="results.jsonl"  # 결과 저장 경로
   )
   ```

3. **평가 시스템**
   - `gaia_scorer`: Official GAIA scoring logic
     - 숫자: normalize 후 exact match
     - 리스트: 원소별 비교
     - 문자열: normalize (공백·구두점 제거) 후 exact match

4. **관측성 (Observability)**
   ```python
   telemetry_config = GAIATelemetryConfig(
       enable_tracing=True,
       trace_to_file=True,
       file_path="gaia_traces.jsonl",
       otlp_endpoint="http://localhost:4318"  # Aspire Dashboard 등
   )
   ```
   - OpenTelemetry 통합 트레이싱
   - Span별 태스크 실행 추적
   - 로컬 파일/OTLP 엔드포인트 동시 export 가능

5. **결과 뷰어**
   ```bash
   uv run gaia_viewer "gaia_results_level1.jsonl" --detailed
   ```

### 의존성
- `pydantic>=2.0.0`
- `opentelemetry-api>=1.39.0`
- `tqdm>=4.60.0`
- `huggingface-hub>=0.20.0`
- `orjson>=3.8.0`
- `pyarrow>=10.0.0` (Parquet 파일 읽기)

### 연구 활용 방안
- RAG 시스템의 질문-답변 정확도 평가
- Tool-use agent의 멀티스텟 추론 능력 측정
- 다양한 LLM 백엔드 성능 비교 (GPT-4o, GPT-5, Claude, Gemini 등)
- 프롬프트 엔지니어링 효과 측정

---

## ⚡ 모듈 2: Lightning (RL Training)

### 목적
**Agent-lightning**과 통합하여 에이전트를 **강화학습(RL)**로 학습

### 핵심 구성요소

#### 주요 클래스 (`__init__.py`, 34 lines)
```python
from agent_framework.lab.lightning import AgentFrameworkTracer

class AgentFrameworkTracer(AgentOpsTracer):
    """Agent-framework observability를 Agent-lightning으로 브릿지"""
    def init(self) -> None:
        OBSERVABILITY_SETTINGS.enable_instrumentation = True
        super().init()
```

### 주요 기능

1. **RL 알고리즘 지원**
   - VERL (Versatile RL) 기반: GRPO, PPO, Reinforce++
   - Ray 기반 분산 트레이닝
   - Multi-GPU, FSDP offloading 지원

2. **사용 패턴**
   ```python
   from agent_framework.lab.lightning import AgentFrameworkTracer
   from agentlightning import rollout, Trainer, LLM
   from agentlightning.algorithm.verl import VERL
   
   # 1. 에이전트 함수 정의 (rollout 데코레이터)
   @rollout
   async def math_agent(task: TaskType, llm: LLM) -> float:
       async with ChatAgent(...) as agent:
           result = await agent.run(task["question"])
           # 평가 로직...
           return evaluation_score
   
   # 2. Tracer 초기화
   tracer = AgentFrameworkTracer()
   
   # 3. Trainer로 학습
   trainer = Trainer(
       algorithm=VERL(config),
       tracer=tracer,
       n_workers=2
   )
   trainer.fit(math_agent, train_dataset, val_data=val_dataset)
   ```

### 샘플 예제

#### 예제 1: Math Agent (`train_math_agent.py`)
- **데이터셋**: Calc-X subset
- **도구**: MCP calculator server
- **모델**: Qwen2.5-1.5B-Instruct
- **최소 요구사항**: 40GB GPU 메모리
- **결과**: Validation accuracy 10% → 35% (8 steps)

#### 예제 2: TAU2 Agent (`train_tau2_agent.py`)
- **데이터셋**: TAU2 airline domain (50/50 train/val split)
- **구조**: Multi-agent (assistant + user simulator)
- **특징**: `LitAgent` 클래스 기반 (rollout보다 고급)
- **결과**: Validation accuracy 28% → 40% (8 epochs)

### 의존성
- `agentlightning>=0.2.0,<0.3.0`
- Ray, vLLM, PyTorch (Agent-lightning 설치 시 함께 설치)

### 연구 활용 방안
- 프롬프트 최적화 (Prompt Optimization)
- 정책 개선 (Policy Improvement)
- Tool-use 전략 학습
- 멀티턴 대화 품질 향상

---

## 🎯 모듈 3: TAU2 (τ²-bench Customer Service Benchmark)

### 목적
**고객지원 에이전트**를 멀티턴 시뮬레이션 환경에서 평가

### 지원 도메인
| 도메인 | 상태 | 설명 |
|--------|------|------|
| **airline** | ✅ 지원 | 항공 예약·변경·고객지원 |
| **retail** | 🚧 개발중 | 이커머스 고객지원 |
| **telecom** | 🚧 개발중 | 통신 서비스 지원 |

### 핵심 구성요소

#### 주요 클래스 (`runner.py`, 424 lines)
```python
from agent_framework.lab.tau2 import TaskRunner

class TaskRunner:
    """
    Multi-agent workflow orchestration for TAU2 benchmarks
    
    - Assistant Agent: 도메인 정책 준수, 툴 사용 가능
    - User Simulator: 리얼한 고객 행동 시뮬레이션, 툴 없음
    """
```

### 주요 기능

#### 1. Multi-Agent Workflow Architecture
```
┌─────────────┐
│ Orchestrator│ (FunctionExecutor: 메시지 라우팅·역할 플립)
└──────┬──────┘
       │
    ┌──┴──┐              ┌────────┐
    │Asst.│◄─────────────►│  User  │
    │Agent│   Messages    │Simul.  │
    └─────┘   (flipped)   └────────┘
    
    Tools: ✅             Tools: ❌
    Memory: SlidingWindow  Memory: FullContext
```

**Workflow 흐름**:
1. Orchestrator가 assistant message를 user role로 flip → User Simulator에 전달
2. User Simulator 응답 → Orchestrator가 user role로 flip → Assistant에 전달
3. `should_not_stop()` 조건 확인:
   - `step_count >= max_steps`: MAX_STEPS 종료
   - User: `STOP`/`TRANSFER`/`OUT_OF_SCOPE` 발화 → USER_STOP
   - 반복...

#### 2. Assistant Agent 구성
- **툴 접근**: airline environment로부터 book_flight, cancel_booking 등 툴 제공
- **Sliding Window Memory**: `SlidingWindowChatMessageStore`로 토큰 제한 (default 32768)
- **정책 가이드**: 도메인별 policy를 system prompt에 포함

#### 3. User Simulator 구성
- **리얼한 고객 행동**: tau2 global user sim guidelines 활용
- **Full Context Memory**: 전체 대화 히스토리 유지
- **종료 신호**: STOP/TRANSFER/OUT_OF_SCOPE 토큰 발화로 workflow 종료

#### 4. 평가 시스템
```python
def evaluate(
    self, 
    task: Task, 
    conversation: list[ChatMessage],
    termination_reason: TerminationReason | None
) -> float:
    """TAU2 종합 평가 시스템으로 보상 계산"""
    # EvaluationType.ALL: 태스크 완료, 정책 준수, 대화 품질 종합 평가
    self.full_reward_info = evaluate_simulation(
        simulation=simulation,
        task=task,
        evaluation_type=EvaluationType.ALL,
        solo_mode=False,  # multi-agent 대화
        domain="airline"
    )
    return self.full_reward_info.reward
```

### 벤치마크 결과 (Airline Domain)
| Agent Model | User Model | Success Rate |
|-------------|------------|-------------|
| gpt-5 | gpt-4.1 | 62.0% |
| gpt-5-mini | gpt-4.1 | 52.0% |
| gpt-4.1 | gpt-4.1 | 60.0% |
| gpt-4.1-mini | gpt-4.1 | 50.0% |
| gpt-4o | gpt-4.1 | 42.0% |
| gpt-4o-mini | gpt-4.1 | 26.0% |

### 의존성
- `pydantic>=2.0.0`
- `tiktoken>=0.11.0`
- `loguru>=0.7.3`
- `numpy`
- `tau2-bench` (Git 소스 설치 필요)

### 연구 활용 방안
- 멀티 에이전트 대화 오케스트레이션 연구
- 고객지원 도메인 실험 (airline, retail, telecom)
- Tool-use 전략 평가 (booking, cancellation 등)
- Policy adherence 측정

---

## 🔗 네임스페이스 구조

`namespace/agent_framework/lab/{gaia,lightning,tau2}/__init__.py`에서:
```python
from agent_framework_lab_gaia import *  # 예: gaia
```

이렇게 하면 사용자가:
```python
from agent_framework.lab.gaia import GAIA
from agent_framework.lab.lightning import AgentFrameworkTracer
from agent_framework.lab.tau2 import TaskRunner
```
로 간결하게 import할 수 있습니다.

---

## 📚 참고 링크

- **원본 레포**: [microsoft/agent-framework](https://github.com/microsoft/agent-framework)
- **Lab 패키지 경로**: `python/packages/lab`
- **GAIA Benchmark**: [HuggingFace gaia-benchmark/GAIA](https://huggingface.co/datasets/gaia-benchmark/GAIA)
- **Agent-lightning**: [microsoft/agent-lightning](https://github.com/microsoft/agent-lightning)
- **TAU2 Benchmark**: [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench)

---

## ✅ 결론

`agent-framework-lab`은 **에이전트 연구·실험·평가를 위한 종합 툴킷**입니다:

- **GAIA**: 범용 어시스턴트 벤치마크로 RAG/tool-use 평가
- **Lightning**: RL로 에이전트 학습 및 프롬프트 최적화
- **TAU2**: 멀티 에이전트 고객지원 시뮬레이션 평가

**연구 가치**: GAIA evaluator + TAU2 workflow orchestration + Lightning RL 조합으로 에이전트 신뢰성·평가·개선 파이프라인 구축 가능합니다.

---

**분석 작성**: 2026년 1월 16일  
**분석 대상**: Microsoft Agent Framework Lab v1.0.0b260114
