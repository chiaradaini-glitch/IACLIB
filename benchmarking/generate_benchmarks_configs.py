
# This script can be used to generate multiple run configs for a range of granularities, cuda threads and blocks

# set granularities range you want for your benchmark session. (start, end, step)
# gs = range(2,14+1,4)
gs = range(2,2+1,4)
# set cuda threads range you want for your benchmark session. (start, end, step)
ts = range(32,32+1,32)
# set cuda blocks range you want for your benchmark session. (start, end, step)
bs = range(1,1+1,1)

out_dir = "benchmarks_configs"






import json

template_file_path = 'template_conv_gxx_txxx_bxx.json'
with open(template_file_path, 'r', encoding='utf-8') as in_json_file:
    template_conf = json.load(in_json_file)

# print(template_conf)
# print(template_conf['network']['layers'][0]['granularity'])
# print(template_conf['network']['layers'][0]['force_cuda_threads_conf']['numThreadsPerBlock_x'])

# print(gs)
# print(ts)
# print(bs)


for g in gs:            # granularities
    for t in ts:        # threads
        for b in bs:    # blocks
            # print(g, t, b)
            # template_conf[]
            template_conf['network']['layers'][0]['granularity'] = g
            template_conf['network']['layers'][0]['force_cuda_threads_conf']['numThreadsPerBlock_x'] = t
            template_conf['network']['layers'][0]['force_cuda_threads_conf']['numBlocks_x'] = b
            file_path = out_dir + '/conv_g' + f"{g:0>{2}}" + "_t" + f"{t:0>{3}}" + "_b" + f"{b:0>{2}}" + ".json"
            with open(file_path, 'w', encoding='utf-8') as out_json_file:
                # json_conf = json.dumps(template_conf, indent=4)
                # json.dump(json_conf, out_json_file)
                json.dump(template_conf, out_json_file, indent=4)


exit()

