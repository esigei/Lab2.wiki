**3.Approaches and Methods**
    Part1* 
In this part we use the Irish data set. The first approach was to load the data through the seaborn library. Once the data was loaded, we deployed seaborn library pairplot() method to plot different features of irish data set.
On the classification part, we used Gaussian Naive Bayes.First approach was to split irish data set into training and test set on a 80:20 percentage respectively.Secondly we fit the training set and did  a prediction on the test set.
  `Code:`
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.naive_bayes import GaussianNB
import imp
# Load iris data
iris = sns.load_dataset("iris")
#part a
sns.pairplot(iris, hue="species", height=2.5)
plt.show()
#part b
# splitting data into training and test set with  test size of 20 percent
xtrain,xtest, ytrain, ytest=train_test_split(iris.data, iris.target, test_size=0.2, random_state=0)
gnb=GaussianNB()# creating an instance of Naive Bayes
gnb.fit(xtrain, ytrain)
expected_outcomes = ytest
prediction = gnb.predict(xtest)
print("Accuracy: ", metrics.accuracy_score(expected_outcomes, prediction))
  ``**Part2**``
``In part two we used irish data set. First was to load the data and split into test and training set.This part involves implementation of various kernels of support vector machine.We first applied the polynomial kernel with a degree of 4,fitted the training data and printed out accuracy of the test set.On the second part we used rbf kernel with different values of C and gamma.We noted that :Poly Kernel has an accuracy of 96.67% ,RBF kernel has 95.0% accuracy while rbf kernel with change in C and gamma ``
``gave a least accuracy of 91.67%. So the polynomial Kernel gives the best fit and better accuracy.``
  ``code:``

```from sklearn.model_selection import train_test_split```
```from sklearn import datasets```
```from sklearn import svm```
```iris=datasets.load_iris()```
```xtrain,xtest,ytrain,ytest=train_test_split(iris.data,iris.target,test_size=0.4,random_state=0)```
```#part a```
```my_classification=svm.SVC(kernel='poly',degree=4).fit(xtrain,ytrain)```
```print("Poly Accuracy: ",my_classification.score(xtest,ytest))```
```#partb```
```myrbf=svm.SVC(kernel='rbf',C=1).fit(xtrain,ytrain)```
```print('RBF Accuracy:',myrbf.score(xtest,ytest))```
```#part C```
```change=svm.SVC(kernel='rbf',C=0.8,gamma='auto').fit(xtrain,ytrain)```
```print('changes: ', change.score(xtest,ytest))```

```#part D```
```"""```
```Poly Kernel has an accuracy of 96.67% ,RBF kernel has 95.0% accuracy while rbf kernel with change in C and gamma ```
```gave a least accuracy of 91.67%. So the polynomial Kernel gives the best fit and better accuracy.```
```"""```
**Part3**
Part 3 of this lab focused on natural language processing. The task involved tokenization, lemmatization and creating bigrams and bigrams frequency. We used harry potter text as a text file.Fist step was to read the file,formatted text by removing non-English words and words with characters less than 3.Then we created tokens of words and tokens of sentences.Then we did lemmatization on every word in tokens of words.The we used the nltk bigram methods to find the bigrams of tokens.Next we used the frequency distribution library to output the top five most frequent bigrams.
The last approach was to find the sentences with most frequent bigrams. First, we created tokens of sentences,an array to hold sentences with top five bigrams. Then we used a range iterator to find a sentence in token of sentences that have most frequent bigrams and appended it to the array.
 code:
`from nltk.corpus import stopwords`
`import nltk`
`from nltk.stem import WordNetLemmatizer`
`from nltk.tokenize import word_tokenize`

`# Text formatting ignoring non english words`
`stop = stopwords.words('english')`
`stop.append("n't")`
`# Opening and reading file`
`f = open('potter.txt')`
`raw = f.read()`
`# Tokenizing words in the file`
`tokens = nltk.word_tokenize(raw)`
`# Word formatting, ignores words with less than 3 characters`
`tokens = [token for token in tokens if token not in stop]`
`tokens = [word for word in tokens if len(word) >= 3]#`
`tokens = [word.lower() for word in tokens]`
`# Part a: Lemmatization`
`lemmatizer=WordNetLemmatizer()# Creating an instance of WordNetLemmatizer`
`print("lemmatized words:")`
`for word in tokens:`
    `print(word)#print whe words in file`
    `print(lemmatizer.lemmatize(word,'v'))#prints the base form of verbs in words file`
`# Create bigrams`
`bgs = nltk.bigrams(tokens)`

`# compute frequency distribution for all the bigrams in the text`
`fdist = nltk.FreqDist(bgs)`
`# Selecting and printing the top 5 bigrams`
`top_grams2 = sorted(fdist.items(), key=lambda x: x[1], reverse=True)[:5]`
`print(top_grams2)`

`# sent_text = nltk.sent_tokenize(raw)`
`tg = zip(*(top_grams2))`
`tg = list(tg)`
`bg1 = tg[0]`
`print(bg1)`

`# Creating tokens of sentences in input file`
`sent_text = nltk.sent_tokenize(raw)`
`sent_text = [word.lower() for word in sent_text]`

`summary = [] # array hold sentences that have the top 5 most repeated bigrams`
`for i in range(5):`
    `for sent in sent_text:`
        `if bg1[i][0] and bg1[i][1] in word_tokenize(sent):`
            `summary.append(sent)`
    `# my_sentence=[sent for sent in sent_text if bg1[i][0] and bg1[i][1] in word_tokenize(sent)]`
`print(*summary)`
**Part4**
Part 4 of this lab was to make a justification report based on Kmeans classification accuracy. In this part we used the Kmeans algorithmn in the sklearn library to cluster data based on different values of K.In this part we used two values of K and we noted down the report based on the distance between points and centroid.we use K=2 and K=4 and we noted that there is more accuracy when K is greater.
code:
`import numpy as np`
`from sklearn.cluster import KMeans`

`X = np.array([[1.0, 1.0],[1.5, 2.0],[3.0, 4.0],[5.0, 7.0],[3.5, 5.0],[4.5, 5.0]])`

`kmeans_4 = KMeans(max_iter=100, n_clusters=4, random_state=0)#creates 4 clusters`
`kmeans = KMeans(max_iter=100, n_clusters=2, random_state=0)# creates two clusters`
`kmeans_4.fit(X) #fitting data for 4 clusters`
`kmeans.fit(X) #fitting data for two clusters`
`centers = kmeans_4.cluster_centers_`
`kcenters=kmeans.cluster_centers_`
`print("K=4 Cluster points: \n",centers)`
`print("K=2 Cluster Points: \n",kcenters)`
`"""`
`In Kmeans clustering , data is reassigned/redistributed to the nearest cluster based on the centroid.`
`Accuracy is based on how far or how close the data point is from the centroid. The more the number of `
`clusters (Increasing K) the more the number of centroids in that essence leads to shorter distance between datapoint`
`and centroid hence more accuracy. For example in this instance with a K=1, we get one cluster point/centroid and the `
`distance between data point and the centroid is much more while using a k=4 it resulted in a smaller distance between `
`the points and the centroid hence more accurate.`
`"""`













