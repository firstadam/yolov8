import os
import sys
sys.path.append(os.path.abspath('.'))
import tensorflow as tf
from yolov8.nets.yolov8 import yolov5,loss
from utils.cfg import *
from utils.data_loader import data_loader
import numpy as np

def train():
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4,decay=0.0001,clipnorm=5)
    data_gen=data_loader(imgs_path=imgs_path,labels_path=labels_path,mixup_imgs_path=mixup_imgs_path,img_wh=img_wh,anchors=anchors,\
        batch_size=batch_size,label_file_type='xml',ENHENCEMENTABLE=True,DISPLAY=False)
    yolo_v5=yolov5(input_shape=(416,416,3),class_num=len(class_dict),anchor_infos=data_gen.get_anchor_info(img_wh=img_wh,anchors=anchors),\
            anchor_strategy=[len(anchors[0]),len(anchors[1]),len(anchors[2])],width_multiplier=0.5,depth_multiplier=2)
    if FineTune:
        _=[yolo_v5.load_weights(checkpoints_path)]
    else:
        pass
    
    gen_data=tf.data.Dataset.from_generator(data_gen.batch_generate,(tf.float32,tf.float32))
    gen_data=gen_data.prefetch(buffer_size=batch_size)
    
    for iteration,batch in enumerate(gen_data):
        with tf.GradientTape() as tape:
            pre_outs=yolo_v5(batch[0])
            iou_loss,score_loss=loss(batch[1],pre_outs)
            total_loss=10*iou_loss+10*score_loss
            grads=tape.gradient(total_loss,yolo_v5.trainable_variables)
            optimizer.apply_gradients(zip(grads,yolo_v5.trainable_variables))
            print('iters:',iteration,'iou_loss:%.5f'%iou_loss.numpy(),'score_loss:%.5f'%score_loss.numpy())
            if iteration%save_interval==0 and iteration!=0:
                yolo_v5.save_weights(checkpoints_path)
                # yolo_v5.save(filepath=pb_model_path)
                tf.saved_model.save(yolo_v5,pb_model_path)
                
def train_():
    def _parse_function(img_path,label_path):
        str_img_path=str(img_path.numpy())[2:-1]
        str_label_path=str(label_path.numpy())[2:-1]
        return data_gen.single_generate(str_img_path,str_label_path)
    
    def _py_function(img_path,label_path):
        [x,y]=tf.py_function(_parse_function,inp=[img_path,label_path],Tout=[tf.float32,tf.float32])
        return x,y
        
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4,decay=0.0001,clipnorm=5)
    data_gen=data_loader(imgs_path=imgs_path,labels_path=labels_path,mixup_imgs_path=mixup_imgs_path,img_wh=img_wh,anchors=anchors,\
        batch_size=batch_size,label_file_type='xml',ENHENCEMENTABLE=True,DISPLAY=False)
    yolo_v5=yolov5(input_shape=(416,416,3),class_num=len(class_dict),anchor_infos=data_gen.get_anchor_info(img_wh=img_wh,anchors=anchors),\
            anchor_strategy=[len(anchors[0]),len(anchors[1]),len(anchors[2])],width_multiplier=0.5,depth_multiplier=1)
    if FineTune:

        _=[yolo_v5.load_weights(checkpoints_path)]
    else:
        yolo_v5=yolov5(input_shape=(416,416,3),class_num=len(class_dict),anchor_infos=data_gen.get_anchor_info(img_wh=img_wh,anchors=anchors),\
            anchor_strategy=[len(anchors[0]),len(anchors[1]),len(anchors[2])],width_multiplier=0.5,depth_multiplier=1)
    
    dataset_=tf.data.Dataset.from_tensor_slices((np.array(data_gen.file_list)[:,0],np.array(data_gen.file_list)[:,1]))
    dataset_ = dataset_.repeat()
    dataset_=dataset_.shuffle(buffer_size=batch_size)
    dataset_ = dataset_.map(map_func=_py_function)
    dataset_ = dataset_.batch(batch_size=batch_size).prefetch(buffer_size=batch_size)
    
    for iteration,batch in enumerate(dataset_):
        with tf.GradientTape() as tape:
            pre_outs=yolo_v5(batch[0])
            iou_loss,score_loss=loss(batch[1],pre_outs)
            total_loss=10*iou_loss+10*score_loss
            grads=tape.gradient(total_loss,yolo_v5.trainable_variables)
            optimizer.apply_gradients(zip(grads,yolo_v5.trainable_variables))
            print('iters:',iteration,'iou_loss:%.5f'%iou_loss.numpy(),'score_loss:%.5f'%score_loss.numpy())
            if iteration%save_interval==0 and iteration!=0:
                yolo_v5.save_weights(checkpoints_path)
                yolo_v5.save(filepath=pb_model_path)

if __name__=='__main__':
    train()