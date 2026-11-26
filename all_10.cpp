#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <random>
#include <iomanip>
#include <clocale>

using namespace std;

struct TrainingSample {
    vector<double> inputs;
    double expected;
};

template <typename T>
double getAverage(const vector<T>& values) {
    if (values.empty()) {
        return 0;
    }

    double sum = 0;

    for (const auto& value : values) {
        sum += value;
    }

    return sum / values.size();
}

class EventLogger {
private:
    vector<string> events;

public:
    EventLogger() = default;

    ~EventLogger() = default;

    void addEvent(const string& message) {
        events.push_back(message);
        cout << "[LOG] " << message << endl;
    }

    void showEvents() const {
        cout << "\nЖурнал событий:" << endl;

        for (const string& event : events) {
            cout << "- " << event << endl;
        }
    }

    size_t getEventCount() const {
        return events.size();
    }
};

class Neuron {
private:
    vector<double> weights;
    double bias;
    double output;
    double delta;

    double sigmoid(double x) const {
        return 1.0 / (1.0 + exp(-x));
    }

public:
    Neuron(int inputCount, mt19937& generator) {
        uniform_real_distribution<double> distribution(-1.0, 1.0);

        for (int i = 0; i < inputCount; i++) {
            weights.push_back(distribution(generator));
        }

        bias = distribution(generator);
        output = 0;
        delta = 0;
    }

    ~Neuron() = default;

    double calculate(const vector<double>& inputs) {
        double sum = bias;

        for (size_t i = 0; i < weights.size(); i++) {
            sum += weights[i] * inputs[i];
        }

        output = sigmoid(sum);

        return output;
    }

    double getOutput() const {
        return output;
    }

    double getWeight(int index) const {
        return weights[index];
    }

    double getDelta() const {
        return delta;
    }

    void setDelta(double value) {
        delta = value;
    }

    void updateWeight(int index, double value) {
        weights[index] += value;
    }

    void updateBias(double value) {
        bias += value;
    }

    void operator+=(double value) {
        bias += value;
    }
};

class LearningStrategy {
public:
    virtual void update(
        double& parameter,
        double gradient,
        double learningRate
    ) = 0;

    virtual ~LearningStrategy() = default;
};

class GradientDescent : public LearningStrategy {
public:
    void update(
        double& parameter,
        double gradient,
        double learningRate
    ) override {
        parameter -= learningRate * gradient;
    }
};

class NeuralNetwork {
private:
    vector<vector<Neuron>> layers;
    EventLogger& logger;

    vector<double> forward(
        const vector<double>& inputs,
        vector<vector<double>>& activations
    ) {
        activations.clear();
        activations.push_back(inputs);

        vector<double> current = inputs;

        for (auto& layer : layers) {
            vector<double> next;

            for (auto& neuron : layer) {
                next.push_back(neuron.calculate(current));
            }

            activations.push_back(next);
            current = next;
        }

        return current;
    }

public:
    NeuralNetwork(EventLogger& eventLogger)
        : logger(eventLogger) {

        mt19937 generator(42);

        vector<Neuron> hiddenLayer;

        for (int i = 0; i < 4; i++) {
            hiddenLayer.emplace_back(2, generator);
        }

        layers.push_back(move(hiddenLayer));

        vector<Neuron> outputLayer;
        outputLayer.emplace_back(4, generator);

        layers.push_back(move(outputLayer));

        logger.addEvent("Создана нейронная сеть.");
        logger.addEvent("Создан скрытый слой.");
        logger.addEvent("Создан выходной слой.");
    }

    ~NeuralNetwork() = default;

    double predict(const vector<double>& inputs) {
        vector<vector<double>> activations;

        return forward(inputs, activations)[0];
    }

    void train(


const vector<TrainingSample>& data,
        LearningStrategy& strategy,
        int epochs,
        double learningRate
    ) {
        logger.addEvent("Начато обучение сети.");

        for (int epoch = 1; epoch <= epochs; epoch++) {
            vector<double> errors;

            for (const auto& sample : data) {
                vector<vector<double>> activations;

                vector<double> result =
                    forward(sample.inputs, activations);

                double error = result[0] - sample.expected;

                errors.push_back(error * error / 2.0);

                // Расчет ошибки выходного нейрона
                for (auto& neuron : layers.back()) {
                    double value = neuron.getOutput();

                    neuron.setDelta(
                        (value - sample.expected) *
                        value * (1.0 - value)
                    );
                }

                // Расчет ошибок скрытых слоев
                for (int i = static_cast<int>(layers.size()) - 2;
                     i >= 0; i--) {

                    for (size_t j = 0; j < layers[i].size(); j++) {
                        double sum = 0;

                        for (size_t k = 0; k < layers[i + 1].size(); k++) {
                            sum += layers[i + 1][k].getWeight(
                                static_cast<int>(j)
                            ) * layers[i + 1][k].getDelta();
                        }

                        double value = layers[i][j].getOutput();

                        layers[i][j].setDelta(
                            sum * value * (1.0 - value)
                        );
                    }
                }

                // Обновление весов
                for (size_t i = 0; i < layers.size(); i++) {
                    for (auto& neuron : layers[i]) {
                        for (size_t j = 0;
                             j < activations[i].size(); j++) {

                            double weight = neuron.getWeight(
                                static_cast<int>(j)
                            );

                            strategy.update(
                                weight,
                                neuron.getDelta() * activations[i][j],
                                learningRate
                            );

                            neuron.updateWeight(
                                static_cast<int>(j),
                                weight - neuron.getWeight(
                                    static_cast<int>(j)
                                )
                            );
                        }

                        double bias = 0;

                        strategy.update(
                            bias,
                            neuron.getDelta(),
                            learningRate
                        );

                        neuron.updateBias(bias);
                    }
                }
            }

            if (epoch == 1) {
                logger.addEvent("Обнаружена ошибка при обучении.");
                logger.addEvent("Выполняется корректировка весов.");
            }

            if (epoch % 1000 == 0) {
                double averageError = getAverage(errors);

                cout << "Эпоха: " << epoch
                     << " | Ошибка: "
                     << fixed << setprecision(6)
                     << averageError << endl;
            }
        }

        logger.addEvent("Обучение завершено.");
    }
};

int main() {
    setlocale(LC_ALL, "Russian");

    EventLogger logger;

    NeuralNetwork network(logger);

    GradientDescent algorithm;

    vector<TrainingSample> data = {
        {{0, 0}, 0},
        {{0, 1}, 1},
        {{1, 0}, 1},
        {{1, 1}, 0}
    };

    cout << "\nРезультаты до обучения:\n" << endl;

    for (const auto& sample : data) {
        cout << sample.inputs[0] << " XOR "
             << sample.inputs[1] << " = "
             << network.predict(sample.inputs) << endl;
    }

    cout << "\nНачало обучения...\n" << endl;


network.train(data, algorithm, 10000, 0.7);

    cout << "\nРезультаты после обучения:\n" << endl;

    for (const auto& sample : data) {
        double result = network.predict(sample.inputs);

        cout << sample.inputs[0] << " XOR "
             << sample.inputs[1] << " = "
             << fixed << setprecision(4) << result
             << " | Ответ: " << sample.expected << endl;
    }

    logger.showEvents();

    cout << "\nВсего событий: "
         << logger.getEventCount() << endl;

    return 0;
}