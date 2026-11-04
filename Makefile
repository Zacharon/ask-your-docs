.PHONY: install demo test

install:
	pip install -r requirements.txt

demo:
	python demo.py

test:
	pip install -r requirements-dev.txt
	python -m pytest
