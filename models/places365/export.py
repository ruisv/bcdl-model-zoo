# Export a CSAIL Places365 scene classifier (CC BY weights) to ONNX:
# input  images [1,3,224,224] float RGB in 0..255 *after* the hbm's own
#        mean/scale (ImageNet stats are fused into the .hbm, not this graph),
# output logits [1,365].
import argparse, os, sys
import torch, torchvision


def load(arch, path):
    if arch == "wideresnet18":
        sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
        import wideresnet
        m = wideresnet.resnet18(num_classes=365)
    else:
        m = torchvision.models.__dict__[arch](num_classes=365)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k.replace("module.", ""): v for k, v in ck["state_dict"].items()}
    m.load_state_dict(sd)
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet50", choices=["resnet18", "resnet50", "wideresnet18"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    m = load(a.arch, a.weights)
    x = torch.randn(1, 3, 224, 224)
    torch.onnx.export(m, x, a.output, input_names=["images"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    print("EXPORTED:", a.output)


if __name__ == "__main__":
    main()
