c.ServerApp.terminado_settings = {'shell_command': ['/usr/bin/zsh']}
c.FileContentsManager.delete_to_trash = True
c.ServerApp.iopub_data_rate_limit = 10000000
c.ContentsManager.default_jupytext_formats = "ipynb,py:percent"
c.ContentsManager.jupytext_custom_cmds = {"py": "black -q {} && isort -q {}"}
