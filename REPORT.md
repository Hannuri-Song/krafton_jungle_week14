# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
|  |  |  |  |

## 1. 전체 학습 흐름

아래 shape에서 `B`는 현재 배치의 샘플 수이고 `H`는 은닉층 크기다. MNIST baseline에서 `H=128`이며, 실제 배치 shape는 실행 후 확인한다.

```text
x_batch                       (B, 784)
-> Affine 1                   (B, H)
-> ReLU                       (B, H)
-> Affine 2 / logits          (B, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (B, 10)
-> Affine 2 backward          dW2 / db2 / dx
-> ReLU backward              (B, H)
-> Affine 1 backward          dW1 / db1 / dx
-> optimizer update
```

Forward는 현재 파라미터로 logits를 만들고, Loss는 logits와 정답으로 스칼라 손실을 계산한다. Backward는 이 손실을 각 파라미터로 미분한다. Update는 계산된 gradient를 사용해 다음 배치에 적용할 파라미터를 갱신한다.

## 2. 핵심 구현

### 2.1 Affine

- 입력 차원이 `D`, 출력 차원이 `M`이면 `x`는 `(B, D)`, `W`는 `(D, M)`, `b`는 `(M,)`, 출력은 `(B, M)`이다.
- `dW[i, j]`는 각 샘플의 입력 `x[n, i]`와 출력 gradient `dout[n, j]`를 곱해 배치 전체에서 더한 값이다. 이 합을 행렬로 쓰면 `x.T @ dout`이며 shape는 `(D, M)`이다.
- 같은 `b[j]`가 모든 샘플의 출력 `j`에 더해지므로 해당 출력 gradient를 배치 축으로 합산한다. `db`의 shape는 `(M,)`이다.
- `dW` 계산에 해당 forward에서 받은 입력 `x`가 필요하다. 입력 gradient `dx`는 `dout @ W.T`로 계산하며 shape는 `(B, D)`이다.

### 2.2 ReLU

- forward는 입력이 0 이하인 위치를 불리언 mask로 저장한다.
- 입력이 음수인 구간에서 출력이 상수 0이므로 gradient가 0이다. 입력이 정확히 0인 위치도 이 과제에서는 0으로 처리한다. 양수인 위치의 기울기는 1이므로 `dout`이 그대로 흐른다.

### 2.3 SoftmaxWithLoss

- logits는 클래스별 점수다. Softmax를 적용하면 클래스별 확률이 되고, 한 샘플의 확률 합은 1이다.
- 샘플별 최대 logit을 모든 logit에서 빼면 확률은 그대로이고 가장 큰 지수는 `exp(0)`이 된다. 이렇게 `exp`의 오버플로를 방지한다.
- 10개 logits가 모두 같으면 각 클래스 확률은 `1/10`이다. 정답 클래스의 cross-entropy는 `-ln(1/10) = ln(10)`이다.
- 정답 클래스의 logit gradient는 `(p - 1) / B`이고 나머지는 `p / B`다. `B`로 나누는 것은 손실을 배치 평균으로 계산했기 때문이다.

### 2.4 SGD와 학습 루프

- gradient는 현재 위치에서 손실이 가장 가파르게 증가하는 방향이다. SGD는 여기에 학습률을 곱해 빼서 손실이 줄어드는 방향으로 이동한다.
- 레이어와 `model.params`는 같은 배열을 참조한다. 배열 내용을 제자리에서 갱신하면 다음 forward에서 레이어가 새 값을 사용한다.
- 한 미니배치의 흐름은 logits 계산, 정답과 비교해 손실 계산, 손실에서 파라미터까지 gradient 역전파, SGD 갱신 순서다.

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 |  | 값과 shape |
| 초기 loss | `ln(10)`과 비교 |  | 출력층 forward |
| gradient check | 최대 상대 오차 |  | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 |  ->  | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `python3 tools/selfcheck.py --all` | 미실행 (`pytest` 없음, shape 확인에는 `numpy` 필요) | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 (가중치와 편향 shape로 계산) |
| 첫 epoch loss |  |
| 마지막 epoch loss |  |
| 관찰한 정확도 |  |
| 실행 시간 |  |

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
