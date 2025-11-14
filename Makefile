.PHONY: build run clean

IMAGE_NAME = vlm-evaluator

build:
	docker build -t $(IMAGE_NAME) .

run:
	docker run -v $(PWD)/results:/app/results $(IMAGE_NAME)

clean:
	docker rmi $(IMAGE_NAME)
	rm -rf results/*

help:
	@echo "Comandos disponibles:"
	@echo "  make build  - Construir la imagen Docker"
	@echo "  make run    - Ejecutar la evaluación"
	@echo "  make clean  - Limpiar imagen y resultados" s