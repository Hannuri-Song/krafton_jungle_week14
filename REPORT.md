# REPORT - NumPy 신경망으로 손글씨 숫자 인식

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
|  |  |  |  |

## 구현한 작업

- **Day 1.** `Affine.forward`에서 입력을 저장하고 가중치와 편향을 적용했다. `ReLU.forward`에서 0 이하인 위치를 저장했다. `SoftmaxWithLoss.forward`에서 확률과 배치 평균 손실을 계산했다.
- **Day 2.** 출력층에서 logits의 gradient를 계산하고, ReLU의 mask를 적용했다. `Affine.backward`에서 `dW`, `db`, `dx`를 구해 이전 레이어로 gradient를 전달했다.
- **Day 3.** `SGD.update`에서 파라미터 배열을 제자리 갱신했다. `train()`에서 미니배치의 네 단계를 연결하고 각 에포크의 평균 손실을 기록했다. 기존 TODO 주석을 단계별 설명으로 남겼다.

## 1. 전체 학습 흐름

**실제 실행한 배치의 shape는 어떻게 바뀌었는가?**

MNIST 학습 첫 배치에서 이미지 128개와 정답 128개를 사용했다. 은닉층 크기도 128이다. 정답 배열 `y_batch`의 shape는 `(128,)`이며 손실 계산에 사용한다.

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            스칼라 ()

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2 (128, 10), db2 (10,), dx (128, 128)
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1 (784, 128), db1 (128,), dx (128, 784)
-> optimizer update
```

**왜 `Forward → Loss → Backward → Update` 순서로 실행하는가?**

Forward는 현재 파라미터로 logits를 만들고, Loss는 logits와 정답으로 스칼라 손실을 계산한다. Backward는 이 손실을 각 파라미터로 미분한다. Update는 계산된 gradient를 사용해 다음 배치에 적용할 파라미터를 갱신한다.

## 2. 핵심 구현

### 2.1 Affine

- **`x @ W + b`에서 각 배열의 shape는 무엇인가?** 배치 크기가 `B`, 입력 차원이 `D`, 출력 차원이 `M`이면 `x`는 `(B, D)`, `W`는 `(D, M)`, `b`는 `(M,)`이다. `b`를 모든 행에 더한 출력은 `(B, M)`이다.
- **왜 `dW = x.T @ dout`인가?** `dW[i, j]`는 각 샘플의 `x[n, i]`와 `dout[n, j]`를 곱해 배치 전체에서 더한 값이다. 이 합을 행렬로 쓰면 `x.T @ dout`이고 shape는 `W`와 같은 `(D, M)`이다.
- **왜 `db`를 배치 방향으로 합산하는가?** 모든 샘플의 출력 `j`에 같은 `b[j]`가 더해지므로 `dout[:, j]`의 합이 `db[j]`다. `db`의 shape는 `b`와 같은 `(M,)`이다.
- **왜 forward의 입력을 저장하는가?** `dW`를 계산할 때 해당 배치의 입력 `x`가 필요하다. 이전 레이어에 전달하는 `dx`는 `dout @ W.T`로 계산하며 shape는 `x`와 같은 `(B, D)`이다.

### 2.2 ReLU

- **forward에서 어떤 mask를 저장하는가?** 입력이 0 이하인 위치를 `True`로 표시한 불리언 배열을 저장한다.
- **backward에서 어느 위치의 gradient가 0이 되는가?** 음수 구간에서 출력이 상수 0이므로 gradient가 0이다. 입력이 정확히 0일 때도 이 구현은 gradient를 0으로 처리한다. 양수 구간의 기울기는 1이므로 `dout`을 그대로 전달한다.

### 2.3 SoftmaxWithLoss

- **logits와 확률은 어떻게 다른가?** logits는 모델이 직접 출력한 클래스별 점수다. Softmax는 점수를 0과 1 사이의 확률로 바꾸고, 샘플마다 확률의 합을 1로 맞춘다.
- **왜 max-shift를 적용하는가?** 한 샘플의 모든 logits에서 같은 최댓값을 빼면 softmax 분자와 분모에 같은 인수가 곱해져 비율은 그대로다. 가장 큰 지수 값이 `exp(0) = 1`이 되므로 오버플로를 방지한다.
- **모든 logits가 같을 때 왜 loss가 `ln(10)`인가?** 10개 클래스의 확률이 모두 `1/10`이므로 정답 클래스의 cross-entropy는 `-ln(1/10) = ln(10)`이다.
- **gradient가 `(확률 - 정답 one-hot) / batch_size`라는 것은 무슨 뜻인가?** 정답 클래스의 gradient는 `(p - 1) / B`이고 나머지는 `p / B`다. Gradient 반대 방향으로 logits를 움직이면 정답 점수를 높이고 다른 클래스의 점수를 낮추는 방향이 된다. `B`로 나누는 이유는 forward에서 배치 평균 손실을 계산했기 때문이다.

### 2.4 SGD와 학습 루프

- **왜 gradient의 반대 방향으로 이동하는가?** gradient는 현재 위치에서 손실이 가장 가파르게 증가하는 방향이다. SGD는 학습률을 곱한 gradient를 파라미터에서 빼서 반대 방향으로 이동한다.
- **왜 파라미터를 제자리에서 갱신하는가?** 레이어와 `model.params`가 같은 배열을 참조한다. 배열 내용을 직접 바꾸면 다음 forward에 새 값이 반영된다.
- **한 미니배치에서는 어떤 네 단계를 실행했는가?** `model.forward`로 logits를 구하고, `criterion.forward`로 손실을 계산했다. `criterion.backward`의 출력으로 `model.backward`를 호출해 `model.grads`를 채운 다음 `optimizer.update`로 파라미터를 갱신했다.

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | Affine, ReLU, SoftmaxWithLoss, SGD | 28개 통과 | 출력과 gradient의 값 및 shape, 파라미터의 제자리 갱신 |
| 초기 loss | 균등 logits와 학습 전 MNIST 128개를 각각 확인 | `2.3026` 및 `2.4359` | 균등 logits의 손실이 `ln(10)`과 일치하고, MNIST 첫 샘플의 확률 합은 `1.0000` |
| gradient check | MNIST 8개, 은닉층 16개, 파라미터 배열마다 6곳 | 통과, 도구에 표시된 최대 상대 오차 `0.00e+00`, 허용 `1e-6` | 역전파 gradient와 중앙 차분으로 구한 수치 gradient가 허용 오차 안에서 일치 |
| 학습 Smoke | 인공 데이터 1,000개, Adam `0.001`, 5 에포크, 배치 128 | `1.6504` → `0.0071`, 파라미터 배열 4개 모두 변화 | 네 단계 연결과 실제 파라미터 갱신 |
| 전체 테스트 | `.venv/bin/python -m pytest tests/ -q` 및 `.venv/bin/python tools/selfcheck.py --all` | 두 명령 모두 36개 통과, selfcheck의 forward shape 확인 통과 | 단위 테스트, gradient check, 학습 Smoke |

**gradient check는 어떤 두 값을 비교하는가?**

한 파라미터를 `+ε`와 `−ε`만큼 바꿔 계산한 손실 차이를 `2ε`로 나눈 수치 gradient와, backward가 계산한 gradient를 비교한다. 검사 도구는 두 값의 절대 차이가 `1e-8` 이하이면 상대 오차를 0으로 처리한다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 |
| 관찰한 정확도 | 테스트 이미지 10,000개에서 97.05% |
| 실행 시간 | 학습 2.604초 |

**학습 전후 예측은 어떻게 달라졌는가?**

테스트 이미지 첫 10장의 정답을 맞힌 개수가 학습 전 1개에서 학습 후 9개로 늘었다. 학습 후 유일하게 틀린 이미지는 정답이 `5`였고 모델은 `6`으로 예측했다.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| 기본 Python에서 selfcheck 실행 실패 | 필요한 패키지가 다른 환경에 있을 수 있다고 판단 | `python3 tools/selfcheck.py --all` | 기본 Python에서 `pytest`와 `numpy`를 찾지 못했다. | 프로젝트 `.venv`에 의존성을 설치한 뒤 같은 검사에서 36개 테스트와 shape 확인을 통과했다. |
| 첫 MNIST 다운로드 실패 | 다운로드 호스트의 주소를 확인할 수 없는 환경으로 판단 | `.venv/bin/python download_mnist.py` | 실행 환경에서 데이터 호스트의 이름을 해석하지 못했다. | 네트워크 접근이 허용된 환경에서 같은 명령을 실행해 훈련 이미지 60,000개와 테스트 이미지 10,000개를 확인했다. |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| AI | `train()`의 네 단계 연결 구현과 README의 Conda 명령을 `.venv`에서 실행하는 방법 | `SGD.update`를 먼저 구현했고, `.venv`에 의존성을 설치했다. | AI가 학습 스모크 테스트 6개, 전체 테스트 36개, MNIST baseline을 로컬에서 실행했다. |
| `mnist_lab.ipynb` | 인공 데이터 Smoke와 고정 MNIST baseline 실행 조건 | 노트북의 배치 크기, 학습률, 에포크 설정을 확인했다. | 같은 설정으로 실행한 loss와 학습 전후 예측을 위 표에 기록했다. |

## 7. 회고

개인 회고 초안

- **코드와 shape으로 설명할 수 있는 개념은 무엇인가?** Affine의 `dW`는 `W`와 같은 shape를 갖고, `dx`는 해당 레이어의 입력과 같은 shape로 이전 레이어에 전달된다.
- **어떤 개념을 다시 설명해 보면 좋은가?** Softmax의 각 출력이 모든 logits에 의존하는데도 cross-entropy와 함께 미분하면 왜 `(확률 - 정답 one-hot) / B`로 정리되는지 수식으로 유도해 본다.
- **다시 구현한다면 무엇을 먼저 확인할 것인가?** 작은 배치에서 forward 출력과 `dW`, `db`, `dx`의 값과 shape를 손으로 확인한 뒤 gradient check와 학습 테스트를 실행한다.
