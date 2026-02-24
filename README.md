# ipf-progression-prediction

## Important Notebooks

* medgemma_ipf_pipeline.ipynb: Main contest notebook
* medgemma_agentic_ipf.ipynb: Agentic pipeline notebook

## Folder structure

* generation - Follow `generation/README.md` to generate synthetic data.
* ipf-progression-prediction needs to be in `~/workspace` folder or change in start_jupyter.sh file
* Create `~/data/osic-pulmonary-fibrosis-progression/input` folder and download data from https://www.kaggle.com/competitions/osic-pulmonary-fibrosis-progression/data
* Create `~/.tokens` to contain environment variables. Load the huggingface token in this file.
* All .py files are created automatically when the corresponding notebook files are saved.

Additional files/folders. Can be removed from `start_jupyter.sh` if not needed:

* Add any custom settings in `~/jupyter-settings`
* Create `~/kaggle/.kaggle` to save kaggle token
* Create `~/kaggle/.cache` to save any kaggle downloads

## Running the container

* Docker image needs to be created every time there is some change to requirements.txt or Dockerfile
```
docker build -t ipf .
```
* Once docker image is build, then start the container with `./start_jupyter.sh`

## Running Any Generated Python file On Multiple GPUs

Inside the terminal in the container, run the following command.

```
accelerate launch <python-file>.py
```