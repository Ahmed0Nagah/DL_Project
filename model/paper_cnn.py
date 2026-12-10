import keras as k


KERNEL_INITIALIZER = k.initializers.HeUniform()
LEAKY_RELU_SLOPE = 0.3


def build_paper_cnn(input_shape, num_classes):
    model = k.models.Sequential([])
    model.add(k.layers.Input(shape=input_shape))
    add_block(model=model,num_filters=64,num_convs=2,add_pooling=True)
    add_block(model=model,num_filters=128,num_convs=2,add_pooling=True)
    add_block(model=model,num_filters=256,num_convs=3,add_pooling=True)
    add_block(model=model,num_filters=384,num_convs=3,add_pooling=False)
    model.add(k.layers.Flatten())
    model.add(k.layers.Dense(units=256, kernel_initializer=KERNEL_INITIALIZER))
    model.add(k.layers.LeakyReLU(negative_slope=LEAKY_RELU_SLOPE))
    model.add(k.layers.Dense(units=128, kernel_initializer=KERNEL_INITIALIZER))
    model.add(k.layers.LeakyReLU(negative_slope=LEAKY_RELU_SLOPE))
    model.add(k.layers.Dense(units=64, kernel_initializer=KERNEL_INITIALIZER))
    model.add(k.layers.LeakyReLU(negative_slope=LEAKY_RELU_SLOPE))
    model.add(k.layers.Dropout(rate=0.3))
    model.add(k.layers.Dense(units=num_classes, kernel_initializer=KERNEL_INITIALIZER, activation="softmax"))
    

    return model

def add_block(model, num_filters:int, num_convs:int, add_pooling:bool):
    for i in range(num_convs):
        model.add(
            k.layers.Conv2D(filters=num_filters,
                        kernel_size=(3,3),
                        padding="same",
                        kernel_initializer=KERNEL_INITIALIZER
        ))
        model.add(k.layers.LeakyReLU(negative_slope=LEAKY_RELU_SLOPE))
    
    if add_pooling:
        model.add(k.layers.MaxPooling2D(pool_size=(2,2)))

    model.add(k.layers.BatchNormalization())
        
    
    
