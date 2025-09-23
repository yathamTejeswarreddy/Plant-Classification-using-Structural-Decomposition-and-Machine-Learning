%% Plant Classification using Structural Decomposition and Machine Learning
%% Main Script - Plant Leaf Classification System

clear all; close all; clc;

%% 1. Data Preparation and Image Loading
function main_plant_classification()
    % Add paths and initialize
    addpath(genpath('leaf_images')); % Assume images are in this folder
    
    % Parameters
    num_classes = 5; % Adjust based on your dataset
    train_ratio = 0.8;
    
    % Load and preprocess dataset
    [features, labels] = load_and_extract_features();
    
    % Split data
    [train_features, train_labels, test_features, test_labels] = ...
        split_data(features, labels, train_ratio);
    
    % Normalize features
    [train_features_norm, test_features_norm, norm_params] = ...
        normalize_features(train_features, test_features);
    
    % Apply PCA (Eigenvalue Transformation)
    [train_pca, test_pca, pca_params] = ...
        apply_pca(train_features_norm, test_features_norm, 0.95);
    
    % Train and evaluate different classifiers
    evaluate_classifiers(train_pca, train_labels, test_pca, test_labels);
end

%% 2. Feature Extraction Function
function [all_features, all_labels] = load_and_extract_features()
    % This function loads images and extracts comprehensive features
    
    % Initialize storage
    all_features = [];
    all_labels = [];
    
    % Example: Load images from different class folders
    class_folders = {'oak', 'maple', 'birch', 'pine', 'willow'}; % Adjust as needed
    
    for class_idx = 1:length(class_folders)
        folder_path = fullfile('leaf_images', class_folders{class_idx});
        
        if exist(folder_path, 'dir')
            image_files = dir(fullfile(folder_path, '*.jpg'));
            
            for img_idx = 1:length(image_files)
                img_path = fullfile(folder_path, image_files(img_idx).name);
                img = imread(img_path);
                
                % Extract comprehensive features
                features = extract_leaf_features(img);
                
                all_features = [all_features; features];
                all_labels = [all_labels; class_idx];
            end
        end
    end
    
    fprintf('Loaded %d samples with %d features each\n', ...
            size(all_features, 1), size(all_features, 2));
end

%% 3. Comprehensive Feature Extraction
function feature_vector = extract_leaf_features(img)
    % Convert to different color spaces for analysis
    if size(img, 3) == 3
        gray_img = rgb2gray(img);
        lab_img = rgb2lab(img);
        hsv_img = rgb2hsv(img);
    else
        gray_img = img;
        lab_img = repmat(gray_img, [1 1 3]);
        hsv_img = repmat(gray_img, [1 1 3]);
    end
    
    % Preprocess image
    processed_img = preprocess_image(gray_img);
    
    % Extract different types of features
    color_features = extract_color_features(img, lab_img, hsv_img);
    texture_features = extract_texture_features(gray_img);
    morphological_features = extract_morphological_features(processed_img);
    shape_features = extract_shape_features(processed_img);
    
    % Combine all features
    feature_vector = [color_features, texture_features, ...
                     morphological_features, shape_features];
end

%% 4. Image Preprocessing
function processed_img = preprocess_image(gray_img)
    % Enhance image quality and segment leaf
    
    % Histogram equalization
    enhanced_img = adapthisteq(gray_img);
    
    % Gaussian smoothing
    smoothed_img = imgaussfilt(enhanced_img, 1.5);
    
    % Otsu's thresholding for segmentation
    threshold = graythresh(smoothed_img);
    binary_img = imbinarize(smoothed_img, threshold);
    
    % Morphological operations to clean up
    se = strel('disk', 3);
    binary_img = imclose(binary_img, se);
    binary_img = imfill(binary_img, 'holes');
    
    % Keep largest connected component (main leaf)
    cc = bwconncomp(binary_img);
    if cc.NumObjects > 0
        areas = cellfun(@numel, cc.PixelIdxList);
        [~, largest_idx] = max(areas);
        processed_img = false(size(binary_img));
        processed_img(cc.PixelIdxList{largest_idx}) = true;
    else
        processed_img = binary_img;
    end
end

%% 5. Color Feature Extraction
function color_features = extract_color_features(rgb_img, lab_img, hsv_img)
    % Extract color-based features from different color spaces
    
    features = [];
    
    % RGB Statistics
    for channel = 1:3
        channel_data = double(rgb_img(:,:,channel));
        features = [features, mean(channel_data(:)), std(channel_data(:)), ...
                   skewness(channel_data(:)), kurtosis(channel_data(:))];
    end
    
    % LAB Statistics
    for channel = 1:3
        channel_data = lab_img(:,:,channel);
        features = [features, mean(channel_data(:)), std(channel_data(:))];
    end
    
    % HSV Statistics
    for channel = 1:3
        channel_data = hsv_img(:,:,channel);
        features = [features, mean(channel_data(:)), std(channel_data(:))];
    end
    
    % Color Moments
    rgb_double = double(rgb_img);
    for channel = 1:3
        channel_data = rgb_double(:,:,channel) / 255;
        % First moment (mean)
        m1 = mean(channel_data(:));
        % Second moment (variance)
        m2 = var(channel_data(:));
        % Third moment (skewness)
        m3 = moment(channel_data(:), 3);
        features = [features, m1, m2, m3];
    end
    
    color_features = features;
end

%% 6. Texture Feature Extraction
function texture_features = extract_texture_features(gray_img)
    % Extract texture features using multiple methods
    
    features = [];
    
    % Gray Level Co-occurrence Matrix (GLCM)
    glcm = graycomatrix(gray_img, 'Offset', [0 1; -1 1; -1 0; -1 -1], ...
                       'Symmetric', true, 'NumLevels', 8);
    glcm_stats = graycoprops(glcm, {'Contrast', 'Correlation', ...
                            'Energy', 'Homogeneity'});
    
    % Average GLCM features across all directions
    features = [features, mean(glcm_stats.Contrast), ...
               mean(glcm_stats.Correlation), mean(glcm_stats.Energy), ...
               mean(glcm_stats.Homogeneity)];
    
    % Local Binary Pattern (LBP)
    lbp = extractLBPFeatures(gray_img, 'Radius', 2, 'NumNeighbors', 8);
    features = [features, lbp(1:10)]; % Use first 10 LBP features
    
    % Gabor Filters
    gabor_features = extract_gabor_features(gray_img);
    features = [features, gabor_features];
    
    % Statistical texture measures
    stats = [std(double(gray_img(:))), var(double(gray_img(:))), ...
            skewness(double(gray_img(:))), kurtosis(double(gray_img(:)))];
    features = [features, stats];
    
    texture_features = features;
end

%% 7. Gabor Filter Features
function gabor_features = extract_gabor_features(gray_img)
    % Apply Gabor filters at different orientations and frequencies
    
    features = [];
    wavelengths = [2, 4, 8, 16];
    orientations = [0, 45, 90, 135];
    
    for w = wavelengths
        for o = orientations
            gabor_filter = gabor(w, o);
            filtered_img = imfilter(double(gray_img), gabor_filter, 'conv');
            
            % Extract statistical measures from filtered image
            features = [features, mean(abs(filtered_img(:))), ...
                       std(abs(filtered_img(:)))];
        end
    end
    
    gabor_features = features;
end

%% 8. Morphological Feature Extraction
function morphological_features = extract_morphological_features(binary_img)
    % Extract morphological and geometric features
    
    features = [];
    
    % Basic morphological operations
    se = strel('disk', 3);
    
    % Opening and closing
    opened = imopen(binary_img, se);
    closed = imclose(binary_img, se);
    
    % Top-hat and bottom-hat transforms
    tophat = imtophat(binary_img, se);
    bothat = imbothat(binary_img, se);
    
    % Extract statistics from morphological operations
    operations = {opened, closed, tophat, bothat};
    for i = 1:length(operations)
        op_img = operations{i};
        features = [features, sum(op_img(:)) / numel(op_img)];
    end
    
    % Distance transform
    dist_transform = bwdist(~binary_img);
    features = [features, max(dist_transform(:)), mean(dist_transform(:))];
    
    morphological_features = features;
end

%% 9. Shape Feature Extraction
function shape_features = extract_shape_features(binary_img)
    % Extract geometric and shape-based features
    
    features = [];
    
    % Region properties
    props = regionprops(binary_img, 'Area', 'Perimeter', 'Eccentricity', ...
                       'MajorAxisLength', 'MinorAxisLength', 'Orientation', ...
                       'ConvexArea', 'Solidity', 'Extent');
    
    if ~isempty(props)
        % Use the largest region
        [~, max_idx] = max([props.Area]);
        main_region = props(max_idx);
        
        % Basic shape measurements
        area = main_region.Area;
        perimeter = main_region.Perimeter;
        
        % Shape factors
        circularity = 4 * pi * area / (perimeter^2);
        aspect_ratio = main_region.MajorAxisLength / main_region.MinorAxisLength;
        
        features = [features, area, perimeter, circularity, aspect_ratio, ...
                   main_region.Eccentricity, main_region.Solidity, ...
                   main_region.Extent];
    else
        features = zeros(1, 7);
    end
    
    % Fourier descriptors for boundary analysis
    boundary = bwboundaries(binary_img);
    if ~isempty(boundary)
        b = boundary{1}; % Use the first (largest) boundary
        if size(b, 1) > 10
            fourier_desc = extract_fourier_descriptors(b, 10);
            features = [features, fourier_desc];
        else
            features = [features, zeros(1, 10)];
        end
    else
        features = [features, zeros(1, 10)];
    end
    
    shape_features = features;
end

%% 10. Fourier Descriptors
function descriptors = extract_fourier_descriptors(boundary, num_desc)
    % Extract Fourier descriptors from boundary
    
    % Convert boundary to complex representation
    z = boundary(:,2) + 1i * boundary(:,1);
    
    % Center the boundary
    z = z - mean(z);
    
    % Compute FFT
    Z = fft(z);
    
    % Extract magnitude of first few coefficients (excluding DC)
    descriptors = abs(Z(2:num_desc+1))' / abs(Z(2)); % Normalize by first AC component
    
    % Handle case where boundary is too small
    if length(descriptors) < num_desc
        descriptors = [descriptors, zeros(1, num_desc - length(descriptors))];
    end
end

%% 11. Data Splitting and Normalization
function [train_features, train_labels, test_features, test_labels] = ...
         split_data(features, labels, train_ratio)
    
    % Stratified sampling to maintain class distribution
    unique_labels = unique(labels);
    train_idx = [];
    test_idx = [];
    
    for i = 1:length(unique_labels)
        class_idx = find(labels == unique_labels(i));
        num_train = round(length(class_idx) * train_ratio);
        
        % Random permutation
        rand_idx = randperm(length(class_idx));
        train_class_idx = class_idx(rand_idx(1:num_train));
        test_class_idx = class_idx(rand_idx(num_train+1:end));
        
        train_idx = [train_idx; train_class_idx];
        test_idx = [test_idx; test_class_idx];
    end
    
    train_features = features(train_idx, :);
    train_labels = labels(train_idx);
    test_features = features(test_idx, :);
    test_labels = labels(test_idx);
end

function [train_norm, test_norm, norm_params] = ...
         normalize_features(train_features, test_features)
    
    % Z-score normalization
    mu = mean(train_features, 1);
    sigma = std(train_features, 1);
    
    % Handle zero standard deviation
    sigma(sigma == 0) = 1;
    
    train_norm = (train_features - mu) ./ sigma;
    test_norm = (test_features - mu) ./ sigma;
    
    norm_params.mu = mu;
    norm_params.sigma = sigma;
end

%% 12. PCA Implementation
function [train_pca, test_pca, pca_params] = ...
         apply_pca(train_features, test_features, variance_retained)
    
    % Compute covariance matrix
    [coeff, score, latent] = pca(train_features);
    
    % Determine number of components to retain
    cumulative_var = cumsum(latent) / sum(latent);
    num_components = find(cumulative_var >= variance_retained, 1);
    
    fprintf('PCA: Using %d components to retain %.1f%% variance\n', ...
            num_components, variance_retained * 100);
    
    % Transform data
    train_pca = score(:, 1:num_components);
    test_pca = (test_features * coeff(:, 1:num_components));
    
    pca_params.coeff = coeff(:, 1:num_components);
    pca_params.num_components = num_components;
end

%% 13. Classification and Evaluation
function evaluate_classifiers(train_features, train_labels, ...
                            test_features, test_labels)
    
    fprintf('\n=== Classifier Evaluation ===\n');
    
    % Convert labels to categorical for some classifiers
    train_labels_cat = categorical(train_labels);
    test_labels_cat = categorical(test_labels);
    
    %% 1. Feed-Forward Backpropagation Neural Network
    fprintf('\n1. Feed-Forward Backpropagation Neural Network:\n');
    ffbp_accuracy = train_ffbp_network(train_features', train_labels, ...
                                      test_features', test_labels);
    
    %% 2. Radial Basis Function Neural Network
    fprintf('\n2. Radial Basis Function Neural Network:\n');
    rbf_accuracy = train_rbf_network(train_features', train_labels, ...
                                    test_features', test_labels);
    
    %% 3. Linear Regression (for comparison)
    fprintf('\n3. Linear Regression:\n');
    linear_accuracy = evaluate_linear_regression(train_features, train_labels, ...
                                               test_features, test_labels);
    
    %% 4. Logistic Regression
    fprintf('\n4. Logistic Regression:\n');
    logistic_accuracy = evaluate_logistic_regression(train_features, train_labels, ...
                                                   test_features, test_labels);
    
    %% Summary
    fprintf('\n=== RESULTS SUMMARY ===\n');
    fprintf('Feed-Forward BP:  %.2f%%\n', ffbp_accuracy);
    fprintf('RBF Network:      %.2f%%\n', rbf_accuracy);
    fprintf('Linear Regression: %.2f%%\n', linear_accuracy);
    fprintf('Logistic Regression: %.2f%%\n', logistic_accuracy);
    
    % Find best classifier
    accuracies = [ffbp_accuracy, rbf_accuracy, linear_accuracy, logistic_accuracy];
    methods = {'FFBP', 'RBF', 'Linear', 'Logistic'};
    [best_acc, best_idx] = max(accuracies);
    fprintf('\nBest Method: %s with %.2f%% accuracy\n', methods{best_idx}, best_acc);
end

%% 14. Feed-Forward Backpropagation Network
function accuracy = train_ffbp_network(train_X, train_Y, test_X, test_Y)
    
    % Create target matrix (one-hot encoding)
    num_classes = length(unique(train_Y));
    train_T = zeros(num_classes, length(train_Y));
    for i = 1:length(train_Y)
        train_T(train_Y(i), i) = 1;
    end
    
    % Create network
    hidden_neurons = 20;
    net = patternnet(hidden_neurons);
    
    % Configure network
    net.trainParam.epochs = 500;
    net.trainParam.lr = 0.01;
    net.trainParam.showWindow = false;
    net.performParam.regularization = 0.01;
    
    % Train network
    net = train(net, train_X, train_T);
    
    % Test network
    test_output = net(test_X);
    [~, predicted_labels] = max(test_output);
    
    % Calculate accuracy
    accuracy = sum(predicted_labels == test_Y') / length(test_Y) * 100;
    fprintf('Accuracy: %.2f%%\n', accuracy);
end

%% 15. RBF Network
function accuracy = train_rbf_network(train_X, train_Y, test_X, test_Y)
    
    % Create target matrix
    num_classes = length(unique(train_Y));
    train_T = zeros(num_classes, length(train_Y));
    for i = 1:length(train_Y)
        train_T(train_Y(i), i) = 1;
    end
    
    % Create RBF network
    spread = 1.0;
    net = newrb(train_X, train_T, 0.0, spread, num_classes*5);
    
    % Test network
    test_output = net(test_X);
    [~, predicted_labels] = max(test_output);
    
    % Calculate accuracy
    accuracy = sum(predicted_labels == test_Y') / length(test_Y) * 100;
    fprintf('Accuracy: %.2f%%\n', accuracy);
end

%% 16. Linear Regression
function accuracy = evaluate_linear_regression(train_X, train_Y, test_X, test_Y)
    
    % Add bias term
    train_X_bias = [ones(size(train_X, 1), 1), train_X];
    test_X_bias = [ones(size(test_X, 1), 1), test_X];
    
    % Solve normal equations
    theta = pinv(train_X_bias' * train_X_bias) * train_X_bias' * train_Y;
    
    % Predict
    predictions = test_X_bias * theta;
    predicted_labels = round(predictions);
    
    % Clamp predictions to valid range
    predicted_labels = max(1, min(max(train_Y), predicted_labels));
    
    % Calculate accuracy
    accuracy = sum(predicted_labels == test_Y) / length(test_Y) * 100;
    fprintf('Accuracy: %.2f%%\n', accuracy);
end

%% 17. Logistic Regression
function accuracy = evaluate_logistic_regression(train_X, train_Y, test_X, test_Y)
    
    % Use MATLAB's built-in multinomial logistic regression
    try
        % Fit multinomial logistic regression model
        mdl = fitcecoc(train_X, train_Y);
        
        % Predict on test data
        predicted_labels = predict(mdl, test_X);
        
        % Calculate accuracy
        accuracy = sum(predicted_labels == test_Y) / length(test_Y) * 100;
        fprintf('Accuracy: %.2f%%\n', accuracy);
        
    catch ME
        fprintf('Error in logistic regression: %s\n', ME.message);
        accuracy = 0;
    end
end

%% 18. Utility Functions

% Function to display feature importance
function display_feature_importance(features, feature_names)
    if nargin < 2
        feature_names = arrayfun(@(x) sprintf('Feature_%d', x), ...
                                1:size(features,2), 'UniformOutput', false);
    end
    
    % Calculate feature variance as a measure of importance
    feature_var = var(features, 0, 1);
    [sorted_var, idx] = sort(feature_var, 'descend');
    
    fprintf('\nTop 10 Most Variable Features:\n');
    for i = 1:min(10, length(idx))
        fprintf('%2d. %s: %.4f\n', i, feature_names{idx(i)}, sorted_var(i));
    end
end

% Function to plot confusion matrix
function plot_confusion_matrix(actual, predicted, class_names)
    if nargin < 3
        class_names = arrayfun(@(x) sprintf('Class %d', x), ...
                              1:max(max(actual), max(predicted)), ...
                              'UniformOutput', false);
    end
    
    % Create confusion matrix
    cm = confusionmat(actual, predicted);
    
    % Plot
    figure;
    imagesc(cm);
    colormap(flipud(gray));
    colorbar;
    
    % Add labels
    title('Confusion Matrix');
    xlabel('Predicted Class');
    ylabel('Actual Class');
    
    % Add text annotations
    for i = 1:size(cm, 1)
        for j = 1:size(cm, 2)
            text(j, i, num2str(cm(i,j)), 'HorizontalAlignment', 'center');
        end
    end
    
    % Set tick labels
    set(gca, 'XTick', 1:length(class_names), 'XTickLabel', class_names);
    set(gca, 'YTick', 1:length(class_names), 'YTickLabel', class_names);
end

%% 19. Main Execution
% Run the main function
main_plant_classification();