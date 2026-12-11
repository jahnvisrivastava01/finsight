install:  ; pip install -r requirements-dev.txt
train:    ; python -m finsight.train
train-fast: ; python -m finsight.train --fast
figures:  ; python -m finsight.report
test:     ; pytest -q
app:      ; streamlit run app.py
