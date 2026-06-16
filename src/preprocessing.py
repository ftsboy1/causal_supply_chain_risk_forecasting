
def split_data(df):
    train = df.iloc[:int(len(df)*0.7)]
    test = df.iloc[int(len(df)*0.7):]
    return train, test
