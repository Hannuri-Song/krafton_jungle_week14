# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 302 | 9조 | 김현광, 송한누리, 이성현 | 교재 학습을 통한 각자 구현 |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요.

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2 (128, 10) / db2(10,) / dx (128,128)
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1 (784, 128) / db1 (128,)  / dx (128,784)
-> optimizer update
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.

순전파로 얻은 값과 정답을 손실 함수에 넣으면 예측이 틀린 정도를 수치로 알 수 있습니다.
그 손실을 줄이기 위해서 역전파 단계에서 출력 쪽에서 전달받은 기울기에 현재 레이어의 미분을 곱해서 입력 쪽으로 전달한다. 그 과정에서 W, b의 기울기를 계산한다. Update 단계에서 계산된 기울기를 이용해 optimizer가 현재 W와 b 값을 조정한다.
-> “손실 계산에는 순전파의 예측값이 필요하고, 역전파에는 손실에서 시작하는 기울기가 필요하며, 파라미터 갱신에는 역전파로 계산한 기울기가 필요하므로 이 순서로 진행합니다.”

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape: x(B, D_in), W(D_in, D_out), b(D_out,)
- `dW = x.T @ dout`이 되는 이유: W와 shape이 같아야 하므로. 같은 W에 대한 배치 전체의 기울기를 합산하는 식이 행렬곱으로 표현되기 때문에
- `db`를 batch 방향으로 합산하는 이유: b가 배치의 모든 샘플에 더해졌으므로, batch 방향으로 합쳐야 함.
- forward 입력을 저장해야 하는 이유: backward에서 재사용하기 때문에

### 2.2 ReLU

- forward에서 저장한 mask: x > 0인 위치
- backward에서 gradient가 0이 되는 위치와 이유: x <= 0인 구간에서 함수가 상수기 때문에 미분값이 0이 됨.

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이: logits는 softmax 함수에 넣기 전 각 클래스에 대해 계산한 점수다. 확률은 softmax 함수를 통과해 각 값이 0~1이고, 클래스 전체 합이 1이 된 값이다.
- max-shift를 적용한 이유: exp()의 overflow 방지를 위해서.
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유: 모든 logits가 같다면 sum_exp_a = 10 * exp_a이므로
    p = 1/10이 되고, -ln(p) = ln(10)이 된다.
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미: logits에 대한 loss의 기울기

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유: gradient는 손실이 가장 빠르게 증가하는 방향이므로, 손실을 줄이기 위해 반대 방향으로 이동한다.
- 파라미터를 제자리에서 갱신해야 하는 이유: 새 배열을 만들어 대입하면 optimizer가 바꾼 값이 레이어에 반영되지 않기 때문
- 한 미니배치에서 실행한 네 단계: forward -> loss -> backward -> update

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | Affine·ReLU 실행, Affine backward shape 확인 | Affine 출력이 기대값과 일치, ReLU 음수·0 출력은 0, 기울기 shape 일치 | forward의 값과 bias broadcasting, backward의 shape |
| 초기 loss | MNIST 128개, seed=0, ln(10)과 비교 | 초기 loss 2.4359, ln(10) 2.3026, 첫 샘플 확률 합 1.0 | 초기 loss가 기준값 근처이며 확률 합이 1임 |
| gradient check | 	MNIST 8개, hidden size=16, seed=0, num_checks=6 | 통과 True, 최대 상대 오차 0.0, 허용 오차 1e-6 | 검사한 파라미터에서 수치 미분과 backward 결과의 일치 |
| 학습 Smoke | 	인공 데이터 1,000개, Adam, lr=0.001, 5 epochs, batch size=128 | loss 1.650 → 0.007, 모든 파라미터 변경 True | 네 단계 연결, loss 감소와 파라미터 변화 |
| 전체 테스트 | `pytest tests/ -v` | 36개 통과, 2.62초 | 테스트에 정의된 전체 검증 조건 충족 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903|
| 관찰한 정확도 | 97.05% |
| 실행 시간 | 34.6s |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
|  |  |  |  |  |
|  |  |  |  |  |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재 / 동료 / AI |  |  |  |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념:
- 아직 설명하기 어려운 개념:
- 다시 구현한다면 먼저 확인할 것:
