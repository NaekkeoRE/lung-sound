# 폐음 수포음 감지 (R&E 연구 시연)

청진기로 녹음한 폐음을 올리면, AI가 잡음을 지운 뒤 수포음이 있는지 분석하는 웹사이트입니다.
모든 계산은 사용자의 브라우저 안에서 이루어지며, 녹음 파일은 서버로 전송되지 않습니다.

**의료 진단 도구가 아닙니다.** 학생 연구 결과를 보여주기 위한 시연용입니다.

## 구성
- `index.html`, `style.css`, `js/main.js`: 화면
- `js/dsp.js`: 소리 처리 (4,000Hz 변환, STFT, 멜 스펙트로그램)
- `js/pipeline.js`, `js/worker.js`: 노이즈 제거와 수포음 분석
- `models/`: 노이즈 제거 U-Net 1개, 수포음 분류 ResNet18 5개 (ONNX, 가중치 int8 저장)
- `lib/`: ONNX Runtime Web 1.31.1 (MIT License)
- `examples/`: 예시 녹음 2개

## 데이터 출처
- ICBHI 2017 Respiratory Sound Database: Rocha BM et al., "A Respiratory Sound Database for the Development of Automated Classification", ICBHI 2017, Springer (2018)
- ESC-50: Piczak KJ, "ESC: Dataset for Environmental Sound Classification", ACM Multimedia 2015 (CC BY-NC 3.0)
- Mini LibriSpeech: OpenSLR 31 (CC BY 4.0)

ESC-50의 이용 조건에 따라 비상업적 목적으로만 사용합니다.
