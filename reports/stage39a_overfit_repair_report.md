# Stage39A：固定256样本过拟合修复

本阶段未覆盖 Stage39，且未运行 formal。固定子集来自冻结 Stage13 训练索引的前256项。

## 证据链
```csv
samples,indices_sha256,thickness_sha256,reflectance_sha256,input_sha256
256,3628246431ad3d06ca24c2deb061e99a54d20e8c2165147d0802f87e662b8a70,eff4c895e55b2a4d08082e0d8e753224aaeb57793102826ba7a0cf21ba199846,4890d7e4a1fdfe069bab67f4e568a2304f0b1b07fa1971fa8d6a9af09463eea2,88425fa54265356613cdece344e43808e494390d6588b509961f23a90f3ef905

```
```csv
samples,mean_mse,max_abs_error,pass
256,0.0,0.0,True

```
```csv
model,parameters,requires_grad,optimizer_parameters,duplicates,all_covered
hybrid,20,20,20,0,True
mlp,8,8,8,0,True
cnn,46,46,46,0,True

```
```csv
model,branch,gradient_norm,nonzero
hybrid,all,0.025096401572227478,True
hybrid,cnn_branch,0.0001825502113206312,True
hybrid,mlp_branch,0.0120695224031806,True
mlp,all,0.1626252830028534,True
mlp,cnn_branch,0.0,False
mlp,mlp_branch,0.0,False
cnn,all,0.276370108127594,True
cnn,cnn_branch,0.0,False
cnn,mlp_branch,0.0,False

```

## Hybrid 修复
原 Stage39 checkpoint 在同一固定子集复算为 3.888 nm，复现成立。去掉 dropout/weight decay、采用 MSE 后，sigmoid 输出达到 0.0400 nm；线性标准化输出达到 0.00556 nm。
```csv
model,run_id,output_parameterization,loss,learning_rate,epochs,dropout,weight_decay,train_mae_nm,train_rmse_nm,std_ratio,out_of_range_ratio,clipped_mae_nm,checkpoint,status
hybrid,h0_original_checkpoint_reevaluation,sigmoid,l1,0.0002,295,0.1,0.01,3.8880257606506348,5.470617294311523,0.9484633803367615,0.0,3.8880257606506348,results\stage39_backbone_architecture\checkpoints\overfit_hybrid_seed0.pt,reproduced_by_checkpoint_reevaluation
hybrid,h1_0.001,sigmoid,mse,0.001,1000,0.0,0.0,0.04003618657588959,0.14272746443748474,0.9991678595542908,0.0,0.04003618657588959,results\stage39a_overfit_repair\checkpoints\h1_0.001.pt,
hybrid,h2_0.001,linear,mse,0.001,1000,0.0,0.0,0.0055575682781636715,0.007167612202465534,0.9999614953994751,0.0,0.0055575682781636715,results\stage39a_overfit_repair\checkpoints\h2_0.001.pt,
hybrid,h3_best,linear,two_stage,0.001,1000,0.0,0.0,0.006887773517519236,0.008816701360046864,0.9999805092811584,0.0,0.006887773517519236,results\stage39a_overfit_repair\checkpoints\h3_best.pt,

```
最佳 Hybrid：`{"model": "hybrid", "run_id": "h2_0.001", "output_parameterization": "linear", "loss": "mse", "learning_rate": 0.001, "epochs": 1000, "dropout": 0.0, "weight_decay": 0.0, "train_mae_nm": 0.0055575682781636715, "train_rmse_nm": 0.007167612202465534, "std_ratio": 0.9999614953994751, "out_of_range_ratio": 0.0, "clipped_mae_nm": 0.0055575682781636715, "checkpoint": "results\\stage39a_overfit_repair\\checkpoints\\h2_0.001.pt"}`。

## 其他骨干复测
```csv
model,run_id,output_parameterization,loss,learning_rate,epochs,dropout,weight_decay,train_mae_nm,train_rmse_nm,std_ratio,out_of_range_ratio,clipped_mae_nm,checkpoint
mlp,mlp_0.001,linear,mse,0.001,1000,0.0,0.0,3.0080065727233887,3.794808864593506,0.9881813526153564,0.0166015625,2.9709415435791016,results\stage39a_overfit_repair\checkpoints\mlp_0.001.pt
mlp,mlp_0.0003,linear,mse,0.0003,1000,0.0,0.0,1.4401267766952515,1.8479832410812378,0.9961836338043213,0.0095703125,1.4282035827636719,results\stage39a_overfit_repair\checkpoints\mlp_0.0003.pt

```
```csv
model,run_id,output_parameterization,loss,learning_rate,epochs,dropout,weight_decay,train_mae_nm,train_rmse_nm,std_ratio,out_of_range_ratio,clipped_mae_nm,checkpoint
cnn,cnn_pool32,linear,mse,0.0003,1000,0.0,0.0,1.7447410821914673,2.206061601638794,1.0004832744598389,0.016015625,1.7251625061035156,results\stage39a_overfit_repair\checkpoints\cnn_pool32.pt
cnn,cnn_pool64,linear,mse,0.0003,1000,0.0,0.0,0.9604656100273132,1.2320096492767334,0.9979208707809448,0.007421875,0.953295886516571,results\stage39a_overfit_repair\checkpoints\cnn_pool64.pt
cnn,cnn_pool128,linear,mse,0.0003,1000,0.0,0.0,2.4049227237701416,3.033464193344116,1.0173038244247437,0.02734375,2.344203233718872,results\stage39a_overfit_repair\checkpoints\cnn_pool128.pt

```
MLP 与 pool=64 CNN 也能在固定样本上达到 PASS，说明先前大误差主要来自训练正则化/损失/优化设定；pool=64 对 CNN 记忆能力有正向作用。

## Pilot
```csv
model,validation_mae_nm,std_ratio,parameters,train_seconds
cnn,28.173690795898438,0.38616126775741577,2524628,
hybrid,28.937734603881836,0.2253909409046173,631636,

```
解锁决定：`{"unlocked": true, "hybrid_pass": true, "pilot_hybrid_minus_cnn_nm": 0.7640438079833984, "formal_recommended": false}`。Hybrid 虽通过记忆门槛，但其 12,000→2,000 泛化没有优于 CNN，且 std ratio 更低，故不建议进入 formal。

通过过拟合只表明训练链路具有记忆能力，不表明单反射谱可唯一反演20层厚度；本结果不能将 20 层正式误差直接归因为多解性，也不足以替换主线 CNN。
