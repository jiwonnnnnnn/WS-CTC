#!/bin/bash

HYDRA_FULL_ERROR=1 CUDA_VISIBLE_DEVICES=0 python /home/nas4/user/jiwon/medical_asr/Korean-Streaming-ASR/NeMo/scripts/asr_context_biasing/eval_greedy_decoding_with_context_biasing_kenlm.py \
            nemo_model_file=/home/nas4/user/jiwon/medical_asr/Korean-Streaming-ASR/Conformer-CTC-BPE.nemo \
            input_manifest=/home/nas4/user/jiwon/medical_asr/Korean-Streaming-ASR/context_biasing_data/olkavs_tts.json \
            preds_output_folder=/home/nas4/user/jiwon/medical_asr/Korean-Streaming-ASR/context_biasing_data/pred_output2 \
            decoder_type=ctc \
            print_cb_stats=True \
            apply_context_biasing=True \
            context_file=/home/nas4/user/jiwon/medical_asr/Korean-Streaming-ASR/context_biasing_data/olkavs_tts_dict_token__.txt \
            beam_threshold=[7.0] \
            context_score=[3.5] \
            ctc_ali_token_weight=[0.7] \
            # kenlm_path=/home/nas4/user/jiwon/new_Korean_AVSR/rnnlm/medical_v2/combined_medical_data_clean_v2_tokenized_train_5gram.arpa
