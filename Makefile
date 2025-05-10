sintr_cpu:
	sintr -A MPHIL-DIS-SL2-CPU -p icelake -N1 -n1 -c 2 -t 1:0:0 --qos=INTR

sintr_gpu:
	sintr -t 1:0:0 -A MPHIL-DIS-SL2-GPU -p ampere --nodes=1 --gres=gpu:1