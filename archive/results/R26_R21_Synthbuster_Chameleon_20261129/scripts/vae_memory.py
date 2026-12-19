import torch
from torch.nn import functional as F


def partitioned_conv(layer, value, tile=64):
    assert layer.padding_mode == 'zeros' and not isinstance(layer.padding, str)
    height, width = value.shape[-2:]
    stride_h, stride_w = layer.stride
    pad_h, pad_w = layer.padding
    dilation_h, dilation_w = layer.dilation
    kernel_h, kernel_w = layer.kernel_size
    span_h = dilation_h*(kernel_h-1)+1
    span_w = dilation_w*(kernel_w-1)+1
    out_h = (height+2*pad_h-span_h)//stride_h+1
    out_w = (width+2*pad_w-span_w)//stride_w+1
    result = None
    for row in range(0,out_h,tile):
        stop = min(row+tile,out_h)
        first = row*stride_h-pad_h
        last = (stop-1)*stride_h-pad_h+span_h
        part = value[...,max(first,0):min(last,height),:]
        if first<0 or last>height:
            part = F.pad(part,(0,0,max(0,-first),max(0,last-height)))
        block = F.conv2d(part,layer.weight,layer.bias,layer.stride,(0,pad_w),layer.dilation,layer.groups)
        assert block.shape[-2:] == (stop-row,out_w)
        if result is None:
            result = block.new_empty((*block.shape[:-2],out_h,out_w))
        result[...,row:stop,:] = block
    return result


def install_oom_fallback(counters):
    forward = torch.nn.Conv2d.forward

    def bounded_conv(layer, value):
        try:
            return forward(layer,value)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
        counters['row_partitioned_convolutions'] += 1
        if layer.stride != (1,1):
            counters['strided_row_partitions'] += 1
        return partitioned_conv(layer,value)

    return bounded_conv


def self_test():
    torch.manual_seed(29)
    value = torch.randn(1,4,37,22,dtype=torch.float64)
    for stride,padding,dilation in [((1,1),(1,1),(1,1)),((2,2),(0,0),(1,1)),
                                    ((2,1),(2,1),(2,1)),((3,2),(1,0),(1,1))]:
        layer = torch.nn.Conv2d(4,6,3,stride=stride,padding=padding,dilation=dilation,groups=2).double()
        with torch.inference_mode():
            torch.testing.assert_close(partitioned_conv(layer,value,tile=3),layer(value),atol=1e-13,rtol=1e-13)


if __name__=='__main__':
    self_test()
    print('STRIDED_PARTITION_REPLAY_PASSED')
