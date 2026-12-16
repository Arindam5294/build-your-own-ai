from ddpm import make_blobs, train_ddpm

def main():
    data = make_blobs()
    d = train_ddpm(data)
    print("sample mean", d.sample(200).mean(0).tolist())

if __name__ == "__main__":
    main()
