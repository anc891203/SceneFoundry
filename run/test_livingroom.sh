save_dir=$1

python scripts/eval/calc_ckl.py hydra/job_logging=none hydra/hydra_logging=none \
                exp_dir=${save_dir} \
                task=scene_livingroom \
                task.network.room_mask_condition=true \
                continue_epoch=0 \
                task.evaluator.weight_file=/home/teng/Desktop/github/PhyScene/models/models/model_134000 \
                evaluation.generate_result_json=true \
                evaluation.jsonname="livingroom.json" \
                evaluation.overlap_type="mesh" \
                evaluation.visual=false \
                evaluation.render2img=false \
                evaluation.without_floor=false \
                evaluation.gapartnet=false \
                evaluation.save_mesh=false \
                evaluation.render_save_path="result_render/livingroom_walkable_w" \
                task.evaluator.n_synthesized_scenes=1000 \
                task.evaluator.num_control=false \
                task.evaluator.obj_num=5 \
                task.evaluator.ratio_control=false \
                task.evaluator.walkable_ratio=0.7
