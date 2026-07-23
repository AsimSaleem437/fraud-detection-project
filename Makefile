.PHONY: install synthetic-data eda pipeline test app clean

install:
	pip install -r requirements.txt --break-system-packages

# Generate a synthetic stand-in dataset (schema-identical to the real one)
# so you can exercise the whole pipeline before downloading the real data.
synthetic-data:
	python -m src.data.generate_synthetic --output data/raw/creditcard.csv

eda:
	python -m src.visualization.eda

# Run the full pipeline: validate -> split -> train -> evaluate
pipeline:
	python main.py

test:
	pytest tests/ -v --cov=src

app:
	streamlit run app.py

clean:
	rm -rf data/interim/* data/processed/* models/*.joblib reports/figures/* reports/*.json logs/*.log
