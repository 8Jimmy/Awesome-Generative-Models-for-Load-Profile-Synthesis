# Awesome Generative Models for Load Profile Synthesis

The extreme weather events that place the greatest stress on power systems are often underrepresented in historical load data. Privacy concerns further restrict access to detailed electricity consumption records. Generative models offer a promising solution to this data scarcity by learning patterns in measured demand and synthesizing new load profiles. For example, when historical observations of cold waves are scarce, generative models can synthesize realistic load profiles under such conditions to augment training datasets and improve downstream forecasting performance.

We organize key papers on generative models for load profile synthesis by application, load type, and model family. We acknowledge that some relevant studies may have been overlooked and welcome suggestions for additions.

## Contents

* **[Application-Oriented](#application-oriented)**
    * [Load Profile Analysis](#load-profile-analysis) — Study daily demand patterns, peak timing, ramps and correlations across customers.
    * [Data Augmentation for Load Forecasting](#data-augmentation-for-load-forecasting) — Train forecasters with limited history or few examples of extreme weather.
    * [Non-Intrusive Load Monitoring](#non-intrusive-load-monitoring) — Generate labeled appliance traces and paired whole-home measurements.
    * [Demand-Side Energy Management](#demand-side-energy-management) — Test home energy controllers, battery operation and EV charging decisions.
    * [Power System Planning and Grid Analysis](#power-system-planning-and-grid-analysis) — Evaluate power flows, voltage profiles and hosting capacity.
    * [Privacy and Data Sharing](#privacy-and-data-sharing) — Assess disclosure risk and the usefulness of synthetic meter readings.
* **[Load-Oriented](#load-oriented)**
    * [Residential Loads](#residential-loads)
    * [Appliance and Equipment Loads](#appliance-and-equipment-loads)
    * [Building Loads](#building-loads)
    * [Electric Vehicle Charging Loads](#electric-vehicle-charging-loads)
    * [Distribution Networks and Regional Loads](#distribution-networks-and-regional-loads)
    * [Net Loads](#net-loads)
* **[Model-Oriented](#model-oriented)**
    * [Statistical Models](#statistical-models)
    * [Variational Autoencoders (VAEs)](#variational-autoencoders-vaes)
    * [Generative Adversarial Networks (GANs)](#generative-adversarial-networks-gans)
    * [Diffusion Models](#diffusion-models)
    * [Vector-Quantized Variational Autoencoders (VQ-VAEs)](#vector-quantized-variational-autoencoders-vq-vaes)
    * [Flow Matching](#flow-matching)
    * [Hybrid Models](#hybrid-models)
* **[Reviews](#reviews)**

## Application-Oriented

### Load Profile Analysis

* <a name="paper-building-gan"></a>Generating realistic building electrical load profiles through the Generative Adversarial Network (GAN) [[link]][building-gan]
    * Z. Wang, T. Hong. Energy and Buildings, 2020.
    * `GAN` Whole-building electricity demand.
* <a name="paper-evgen"></a>EVGen: Adversarial Networks for Learning Electric Vehicle Charging Loads and Hidden Representations [[link]][evgen] [[pdf]][evgen-pdf]
    * R. Buechler, E. Balogun, A. Majumdar, R. Rajagopal. arXiv, 2021.
    * `WGAN-GP` Charging power during individual plug-in sessions.
* <a name="paper-copulas"></a>Conditional Multivariate Elliptical Copulas to Model Residential Load Profiles From Smart Meter Data [[link]][copulas] [[pdf]][copulas-pdf]
    * E. M. Salazar Duque, P. P. Vergara, P. H. Nguyen, A. van der Molen, J. G. Slootweg. IEEE Transactions on Smart Grid, 2021.
    * `Elliptical copulas` Individual and aggregated daily household profiles.
* <a name="paper-cvae"></a>Generating Contextual Load Profiles Using a Conditional Variational Autoencoder [[link]][cvae] [[pdf]][cvae-pdf]
    * C. Wang, S. H. Tindemans, P. Palensky. IEEE PES ISGT Europe, 2022.
    * `Conditional VAE` Commercial and industrial demand conditioned on month and grid power exchange.
* <a name="paper-metadata"></a>Creating synthetic energy meter data using conditional diffusion and building metadata [[link]][metadata] [[code]][metadata-code]
    * C. Fu, H. Kazmi, M. Quintana, C. Miller. Energy and Buildings, 2024.
    * `Conditional diffusion` Meter readings conditioned on building metadata.
* <a name="paper-multiload"></a>MultiLoad-GAN: A GAN-Based Synthetic Load Group Generation Method Considering Spatial-Temporal Correlations [[link]][multiload] [[pdf]][multiload-pdf] [[code]][multiload-code]
    * Y. Hu, Y. Li, L. Song, H. P. Lee, P. J. Rehm, M. Makdad, E. Miller, N. Lu. IEEE Transactions on Smart Grid, 2024.
    * `MultiLoad-GAN` Correlated household profiles on the same transformer.
* <a name="paper-rgan"></a>Synthetic Data Generation for Residential Load Patterns via Recurrent GAN and Ensemble Method [[link]][rgan] [[pdf]][rgan-pdf]
    * X. Liang, Z. Wang, H. Wang. IEEE Transactions on Instrumentation and Measurement, 2024.
    * `ERGAN` Residential load patterns across households.
* <a name="paper-xia"></a>Comparative assessment of generative models for transformer- and consumer-level load profiles generation [[link]][xia] [[code]][xia-code]
    * W. Xia, H. Huang, E. M. Salazar Duque, S. Hou, P. Palensky, P. P. Vergara. Sustainable Energy, Grids and Networks, 2024.
    * `GANs, VAEs and statistical models` Consumer and transformer profiles at 15-, 30- and 60-minute intervals.
* <a name="paper-sociodiff"></a>SocioDiff: A Socio-Aware Diffusion Model for Residential Electricity Consumption Data Generation [[link]][sociodiff] [[code]][sociodiff-code]
    * W. Chen, X. Liu, X. Zhang, J. Shi, H. Yang, Z. Han, Y. Zhang. IEEE Transactions on Smart Grid, 2025.
    * `SocioDiff` Consumption profiles conditioned on household characteristics.
* <a name="paper-twin"></a>Data Center Developments for Flexible Generation Dispatch, Advanced Infrastructure, and Ultra-Fast Digital Twins [[link]][twin] [[pdf]][twin-pdf]
    * G. M. Fischer, R. E. Alden, D. D. Lewis, A. Patrick, D. M. Ionel. IEEE ICRERA, 2025.
    * `GAN` Rack-level AC power traces during AI training, aggregated to study coincident load swings.
* <a name="paper-energydiff"></a>EnergyDiff: Universal Time-Series Energy Data Generation Using Diffusion Models [[link]][energydiff] [[pdf]][energydiff-pdf] [[code]][energydiff-code]
    * N. Lin, P. Palensky, P. P. Vergara. IEEE Transactions on Smart Grid, 2025.
    * `DDPM` Heat pump, household and transformer demand.
* <a name="paper-building-fm"></a>Flow matching for synthetic data generation of residential building load and flexible devices [[link]][building-fm]
    * V. Aryai, M. Goldsworthy, N. Mahdavi. Sustainable Energy Technologies and Assessments, 2026.
    * `Flow matching` Whole-home, air-conditioning, lighting and plug loads.
* <a name="paper-smartmeterfm"></a>SmartMeterFM: Unifying Smart Meter Data Generative Tasks Using Flow Matching Models [[link]][smartmeterfm] [[pdf]][smartmeterfm-pdf] [[code]][smartmeterfm-code]
    * N. Lin, Y. Wang, J. Heres, P. Palensky, P. P. Vergara. arXiv, 2026.
    * `Flow matching` Electricity use by large customers with and without on-site solar generation.

### Data Augmentation for Load Forecasting

* <a name="paper-lsfe"></a>Boost short-term load forecasts with synthetic data from transferred latent space information [[link]][lsfe] [[pdf]][lsfe-pdf]
    * B. Heidrich, L. Mannsperger, M. Turowski, K. Phipps, B. Schäfer, R. Mikut, V. Hagenmeyer. Energy Informatics, 2022.
    * `Conditional VAE and invertible networks` Hourly demand at customer sites with limited meter history.
* <a name="paper-shortage"></a>Performance comparison on improved data-driven building energy prediction under data shortage scenarios in four perspectives: Data generation, incremental learning, transfer learning, and physics-informed [[link]][shortage]
    * G. Li, L. Zhan, X. Fang, J. Gao, C. Xu, X. He, J. Deng, C. Xiong. Energy, 2024.
    * `Conditional VAE` Building consumption data for training an LSTM with limited history.
* <a name="paper-custom"></a>Customized Load Profiles Synthesis for Electricity Customers Based on Conditional Diffusion Models [[link]][custom] [[pdf]][custom-pdf]
    * Z. Wang, H. Zhang. IEEE Transactions on Smart Grid, 2024.
    * `Conditional diffusion` Daily profiles tailored to individual households.
* <a name="paper-esdf"></a>Electricity load forecasting under extreme heat and cold waves [[link]][esdf] [[pdf]][esdf-pdf] [[code]][esdf-code]
    * N. Lu, D. Qin, Y. Zhou, L. Bai, Q. Wen, C. Kang, Y. Wang. Nature Communications, 2026.
    * `Classifier-guided diffusion` Regional load profiles during heat and cold waves for training downstream forecasters.
* <a name="paper-labelfree"></a>Label-free conditional synthesis of load and renewable generation profiles via unsupervised latent disentanglement [[link]][labelfree]
    * T. Qiao, Q. Hou, A. Wang, R. Diao, X. Lu, J. Cao. Applied Energy, 2026.
    * `SK-GMVAE` Residential and substation profiles for underrepresented operating conditions.

### Non-Intrusive Load Monitoring

* <a name="paper-tracegan"></a>TraceGAN: Synthesizing Appliance Power Signatures Using Generative Adversarial Networks [[link]][tracegan] [[pdf]][tracegan-pdf] [[code]][tracegan-code]
    * A. Harell, R. Jones, S. Makonin, I. V. Bajić. IEEE Transactions on Smart Grid, 2021.
    * `GAN` Individual appliance power signatures.
* <a name="paper-ctimegan"></a>Conditional-TimeGAN for Realistic and High-Quality Appliance Trajectories Generation and Data Augmentation in Nonintrusive Load Monitoring [[link]][ctimegan]
    * Z. G. Liu, T. Y. Ji, J. W. Chen, L. J. Zhang, L. L. Zhang, Q. H. Wu. IEEE Transactions on Instrumentation and Measurement, 2024.
    * `Conditional TimeGAN` Appliance trajectories for training disaggregation models.
* <a name="paper-robust-nilm"></a>A diffusion model-based framework to enhance the robustness of non-intrusive load disaggregation [[link]][robust-nilm]
    * Z. Geng, L. Yang, W. Yu. Energy, 2025.
    * `Diffusion` Multi-state appliance power traces.
* <a name="paper-stcvqvae"></a>State-Transition-Constrained Generative Model for NILM Dataset Generation [[link]][stcvqvae]
    * J. Tang, Z. Tian, C. Wu. IEEE Transactions on Smart Grid (Early Access), 2026.
    * `State-transition-constrained VQ-VAE` Paired whole-home and appliance traces with feasible state transitions.
* <a name="paper-tcdit"></a>Temporally-Conditioned Diffusion Transformer for appliance-level load synthesis in Non-Intrusive Load Monitoring [[link]][tcdit]
    * R. S. H. Tie, W.-S. Tan, Z. Y. Ding, M. R. Sanzana, H. Kamil. Energy, 2026.
    * `Diffusion transformer` Continuous appliance traces conditioned on calendar information.

### Demand-Side Energy Management

* <a name="paper-multiscale"></a>Capturing multiscale temporal dynamics in synthetic residential load profiles through Generative Adversarial Networks (GANs) [[link]][multiscale]
    * R. Claeys, R. Cleenwerck, J. Knockaert, J. Desmet. Applied Energy, 2024.
    * `DoppelGANger and wavelets` Annual demand with intraday peaks for solar and battery studies.
* <a name="paper-diffcharge"></a>DiffCharge: Generating EV Charging Scenarios via a Denoising Diffusion Model [[link]][diffcharge] [[pdf]][diffcharge-pdf] [[code]][diffcharge-code]
    * S. Li, H. Xiong, Y. Chen. IEEE Transactions on Smart Grid, 2024.
    * `Denoising diffusion` Battery and station charging profiles for day-ahead market decisions.
* <a name="paper-vaegan"></a>Smart Home Energy Management: VAE-GAN Synthetic Dataset Generator and Q-Learning [[link]][vaegan]
    * M. Razghandi, H. Zhou, M. Erol-Kantarci, D. Turgut. IEEE Transactions on Smart Grid, 2024.
    * `VAE-GAN` Household consumption histories for training a Q-learning controller.

### Power System Planning and Grid Analysis

* <a name="paper-coherent"></a>Coherent load profile synthesis with conditional diffusion for LV distribution network scenario generation [[link]][coherent] [[pdf]][coherent-pdf] [[code]][coherent-code]
    * A. Brash, J. Lu, B. Stephen, B. Brown, R. Atkinson, C. Michie, F. MacIntyre, C. Tachtatzis. Sustainable Energy, Grids and Networks, 2026.
    * `Conditional diffusion` Daily active and reactive power profiles at low-voltage substations.
* <a name="paper-netload"></a>Generating Synthetic Net Load Data for Residential Customers With Physics-Informed Diffusion Models [[link]][netload]
    * S. Zhang, Y. Cheng, J. Qin, N. Yu. IEEE Transactions on Smart Grid, 2026.
    * `Physics-informed diffusion` Residential net load for power flow and hosting capacity studies.

### Privacy and Data Sharing

* <a name="paper-dpwgan"></a>DPWGAN: High-Quality Load Profiles Synthesis With Differential Privacy Guarantees [[link]][dpwgan]
    * J. Huang, Q. Huang, G. Mou, C. Wu. IEEE Transactions on Smart Grid, 2023.
    * `Differentially private WGAN` Smart meter load profiles with user-level differential privacy.
* <a name="paper-faraday"></a>Faraday: Synthetic Smart Meter Generator for the Smart Grid [[link]][faraday] [[pdf]][faraday-pdf] [[code]][faraday-code]
    * S. Chai, G. Chadney. ICLR Workshop on Tackling Climate Change with Machine Learning, 2024.
    * `VAE` Household smart meter readings conditioned on property and technology attributes.
* <a name="paper-evaluation"></a>Defining 'Good': Evaluation Framework for Synthetic Smart Meter Data [[link]][evaluation] [[pdf]][evaluation-pdf]
    * S. Chai, G. Chadney, C. Avery, P. Grunewald, P. Van Hentenryck, P. L. Donti. arXiv, 2024.
    * `VAE and Gaussian mixture` Household demand for testing fidelity, utility and disclosure risk.
* <a name="paper-privload"></a>PrivLoad: Privacy-Preserving Load Profiles Synthesis Based on Diffusion Models [[link]][privload]
    * Q. Yuan, H. Wu, S. He, M. Sun. IEEE Transactions on Smart Grid, 2025.
    * `Differentially private diffusion model` Smart meter load profiles for privacy-preserving load clustering and peak load estimation.

## Load-Oriented

### Residential Loads

* [Conditional Multivariate Elliptical Copulas to Model Residential Load Profiles From Smart Meter Data](#paper-copulas) (2021) [[link]][copulas] [[pdf]][copulas-pdf]
* [Faraday: Synthetic Smart Meter Generator for the Smart Grid](#paper-faraday) (2024) [[link]][faraday] [[pdf]][faraday-pdf] [[code]][faraday-code]
* [Defining 'Good': Evaluation Framework for Synthetic Smart Meter Data](#paper-evaluation) (2024) [[link]][evaluation] [[pdf]][evaluation-pdf]
* [Capturing multiscale temporal dynamics in synthetic residential load profiles through Generative Adversarial Networks (GANs)](#paper-multiscale) (2024) [[link]][multiscale]
* [MultiLoad-GAN: A GAN-Based Synthetic Load Group Generation Method Considering Spatial-Temporal Correlations](#paper-multiload) (2024) [[link]][multiload] [[pdf]][multiload-pdf] [[code]][multiload-code]
* [Synthetic Data Generation for Residential Load Patterns via Recurrent GAN and Ensemble Method](#paper-rgan) (2024) [[link]][rgan] [[pdf]][rgan-pdf]
* [Smart Home Energy Management: VAE-GAN Synthetic Dataset Generator and Q-Learning](#paper-vaegan) (2024) [[link]][vaegan]
* [Customized Load Profiles Synthesis for Electricity Customers Based on Conditional Diffusion Models](#paper-custom) (2024) [[link]][custom] [[pdf]][custom-pdf]
* [Comparative assessment of generative models for transformer- and consumer-level load profiles generation](#paper-xia) (2024) [[link]][xia] [[code]][xia-code]
* [SocioDiff: A Socio-Aware Diffusion Model for Residential Electricity Consumption Data Generation](#paper-sociodiff) (2025) [[link]][sociodiff] [[code]][sociodiff-code]
* [EnergyDiff: Universal Time-Series Energy Data Generation Using Diffusion Models](#paper-energydiff) (2025) [[link]][energydiff] [[pdf]][energydiff-pdf] [[code]][energydiff-code]
* [Flow matching for synthetic data generation of residential building load and flexible devices](#paper-building-fm) (2026) [[link]][building-fm]
* [Label-free conditional synthesis of load and renewable generation profiles via unsupervised latent disentanglement](#paper-labelfree) (2026) [[link]][labelfree]
* [State-Transition-Constrained Generative Model for NILM Dataset Generation](#paper-stcvqvae) (2026) [[link]][stcvqvae]
* [Generating Synthetic Net Load Data for Residential Customers With Physics-Informed Diffusion Models](#paper-netload) (2026) [[link]][netload]

### Appliance and Equipment Loads

* [TraceGAN: Synthesizing Appliance Power Signatures Using Generative Adversarial Networks](#paper-tracegan) (2021) [[link]][tracegan] [[pdf]][tracegan-pdf] [[code]][tracegan-code]
* [Conditional-TimeGAN for Realistic and High-Quality Appliance Trajectories Generation and Data Augmentation in Nonintrusive Load Monitoring](#paper-ctimegan) (2024) [[link]][ctimegan]
* [Data Center Developments for Flexible Generation Dispatch, Advanced Infrastructure, and Ultra-Fast Digital Twins](#paper-twin) (2025) [[link]][twin] [[pdf]][twin-pdf]
* [A diffusion model-based framework to enhance the robustness of non-intrusive load disaggregation](#paper-robust-nilm) (2025) [[link]][robust-nilm]
* [EnergyDiff: Universal Time-Series Energy Data Generation Using Diffusion Models](#paper-energydiff) (2025) [[link]][energydiff] [[pdf]][energydiff-pdf] [[code]][energydiff-code]
* [Flow matching for synthetic data generation of residential building load and flexible devices](#paper-building-fm) (2026) [[link]][building-fm]
* [State-Transition-Constrained Generative Model for NILM Dataset Generation](#paper-stcvqvae) (2026) [[link]][stcvqvae]
* [Temporally-Conditioned Diffusion Transformer for appliance-level load synthesis in Non-Intrusive Load Monitoring](#paper-tcdit) (2026) [[link]][tcdit]

### Building Loads

* [Generating realistic building electrical load profiles through the Generative Adversarial Network (GAN)](#paper-building-gan) (2020) [[link]][building-gan]
* [Boost short-term load forecasts with synthetic data from transferred latent space information](#paper-lsfe) (2022) [[link]][lsfe] [[pdf]][lsfe-pdf]
* [DPWGAN: High-Quality Load Profiles Synthesis With Differential Privacy Guarantees](#paper-dpwgan) (2023) [[link]][dpwgan]
* [Creating synthetic energy meter data using conditional diffusion and building metadata](#paper-metadata) (2024) [[link]][metadata] [[code]][metadata-code]
* [Performance comparison on improved data-driven building energy prediction under data shortage scenarios in four perspectives: Data generation, incremental learning, transfer learning, and physics-informed](#paper-shortage) (2024) [[link]][shortage]
* [Flow matching for synthetic data generation of residential building load and flexible devices](#paper-building-fm) (2026) [[link]][building-fm]
* [Generating Contextual Load Profiles Using a Conditional Variational Autoencoder](#paper-cvae) (2022) [[link]][cvae] [[pdf]][cvae-pdf]
* [PrivLoad: Privacy-Preserving Load Profiles Synthesis Based on Diffusion Models](#paper-privload) (2025) [[link]][privload]
* [SmartMeterFM: Unifying Smart Meter Data Generative Tasks Using Flow Matching Models](#paper-smartmeterfm) (2026) [[link]][smartmeterfm] [[pdf]][smartmeterfm-pdf] [[code]][smartmeterfm-code]


### Electric Vehicle Charging Loads

* [EVGen: Adversarial Networks for Learning Electric Vehicle Charging Loads and Hidden Representations](#paper-evgen) (2021) [[link]][evgen] [[pdf]][evgen-pdf]
* [DiffCharge: Generating EV Charging Scenarios via a Denoising Diffusion Model](#paper-diffcharge) (2024) [[link]][diffcharge] [[pdf]][diffcharge-pdf] [[code]][diffcharge-code]

### Distribution Networks and Regional Loads

* [MultiLoad-GAN: A GAN-Based Synthetic Load Group Generation Method Considering Spatial-Temporal Correlations](#paper-multiload) (2024) [[link]][multiload] [[pdf]][multiload-pdf] [[code]][multiload-code]
* [Comparative assessment of generative models for transformer- and consumer-level load profiles generation](#paper-xia) (2024) [[link]][xia] [[code]][xia-code]
* [EnergyDiff: Universal Time-Series Energy Data Generation Using Diffusion Models](#paper-energydiff) (2025) [[link]][energydiff] [[pdf]][energydiff-pdf] [[code]][energydiff-code]
* [Coherent load profile synthesis with conditional diffusion for LV distribution network scenario generation](#paper-coherent) (2026) [[link]][coherent] [[pdf]][coherent-pdf] [[code]][coherent-code]
* [Label-free conditional synthesis of load and renewable generation profiles via unsupervised latent disentanglement](#paper-labelfree) (2026) [[link]][labelfree]
* [Electricity load forecasting under extreme heat and cold waves](#paper-esdf) (2026) [[link]][esdf] [[pdf]][esdf-pdf] [[code]][esdf-code]

### Net Loads

* [SmartMeterFM: Unifying Smart Meter Data Generative Tasks Using Flow Matching Models](#paper-smartmeterfm) (2026) [[link]][smartmeterfm] [[pdf]][smartmeterfm-pdf] [[code]][smartmeterfm-code]
* [Generating Synthetic Net Load Data for Residential Customers With Physics-Informed Diffusion Models](#paper-netload) (2026) [[link]][netload]

## Model-Oriented

### Statistical Models

* [Conditional Multivariate Elliptical Copulas to Model Residential Load Profiles From Smart Meter Data](#paper-copulas) (2021) [[link]][copulas] [[pdf]][copulas-pdf]
* [Comparative assessment of generative models for transformer- and consumer-level load profiles generation](#paper-xia) (2024) [[link]][xia] [[code]][xia-code]

### Variational Autoencoders (VAEs)

* [Generating Contextual Load Profiles Using a Conditional Variational Autoencoder](#paper-cvae) (2022) [[link]][cvae] [[pdf]][cvae-pdf]
* [Boost short-term load forecasts with synthetic data from transferred latent space information](#paper-lsfe) (2022) [[link]][lsfe] [[pdf]][lsfe-pdf]
* [Performance comparison on improved data-driven building energy prediction under data shortage scenarios in four perspectives: Data generation, incremental learning, transfer learning, and physics-informed](#paper-shortage) (2024) [[link]][shortage]
* [Comparative assessment of generative models for transformer- and consumer-level load profiles generation](#paper-xia) (2024) [[link]][xia] [[code]][xia-code]
* [Faraday: Synthetic Smart Meter Generator for the Smart Grid](#paper-faraday) (2024) [[link]][faraday] [[pdf]][faraday-pdf] [[code]][faraday-code]
* [Defining 'Good': Evaluation Framework for Synthetic Smart Meter Data](#paper-evaluation) (2024) [[link]][evaluation] [[pdf]][evaluation-pdf]
* [Label-free conditional synthesis of load and renewable generation profiles via unsupervised latent disentanglement](#paper-labelfree) (2026) [[link]][labelfree]

### Generative Adversarial Networks (GANs)

* [Generating realistic building electrical load profiles through the Generative Adversarial Network (GAN)](#paper-building-gan) (2020) [[link]][building-gan]
* [EVGen: Adversarial Networks for Learning Electric Vehicle Charging Loads and Hidden Representations](#paper-evgen) (2021) [[link]][evgen] [[pdf]][evgen-pdf]
* [TraceGAN: Synthesizing Appliance Power Signatures Using Generative Adversarial Networks](#paper-tracegan) (2021) [[link]][tracegan] [[pdf]][tracegan-pdf] [[code]][tracegan-code]
* [DPWGAN: High-Quality Load Profiles Synthesis With Differential Privacy Guarantees](#paper-dpwgan) (2023) [[link]][dpwgan]
* [MultiLoad-GAN: A GAN-Based Synthetic Load Group Generation Method Considering Spatial-Temporal Correlations](#paper-multiload) (2024) [[link]][multiload] [[pdf]][multiload-pdf] [[code]][multiload-code]
* [Synthetic Data Generation for Residential Load Patterns via Recurrent GAN and Ensemble Method](#paper-rgan) (2024) [[link]][rgan] [[pdf]][rgan-pdf]
* [Comparative assessment of generative models for transformer- and consumer-level load profiles generation](#paper-xia) (2024) [[link]][xia] [[code]][xia-code]
* [Conditional-TimeGAN for Realistic and High-Quality Appliance Trajectories Generation and Data Augmentation in Nonintrusive Load Monitoring](#paper-ctimegan) (2024) [[link]][ctimegan]
* [Capturing multiscale temporal dynamics in synthetic residential load profiles through Generative Adversarial Networks (GANs)](#paper-multiscale) (2024) [[link]][multiscale]
* [Data Center Developments for Flexible Generation Dispatch, Advanced Infrastructure, and Ultra-Fast Digital Twins](#paper-twin) (2025) [[link]][twin] [[pdf]][twin-pdf]

### Diffusion Models

* [Creating synthetic energy meter data using conditional diffusion and building metadata](#paper-metadata) (2024) [[link]][metadata] [[code]][metadata-code]
* [Customized Load Profiles Synthesis for Electricity Customers Based on Conditional Diffusion Models](#paper-custom) (2024) [[link]][custom] [[pdf]][custom-pdf]
* [DiffCharge: Generating EV Charging Scenarios via a Denoising Diffusion Model](#paper-diffcharge) (2024) [[link]][diffcharge] [[pdf]][diffcharge-pdf] [[code]][diffcharge-code]
* [SocioDiff: A Socio-Aware Diffusion Model for Residential Electricity Consumption Data Generation](#paper-sociodiff) (2025) [[link]][sociodiff] [[code]][sociodiff-code]
* [EnergyDiff: Universal Time-Series Energy Data Generation Using Diffusion Models](#paper-energydiff) (2025) [[link]][energydiff] [[pdf]][energydiff-pdf] [[code]][energydiff-code]
* [A diffusion model-based framework to enhance the robustness of non-intrusive load disaggregation](#paper-robust-nilm) (2025) [[link]][robust-nilm]
* [PrivLoad: Privacy-Preserving Load Profiles Synthesis Based on Diffusion Models](#paper-privload) (2025) [[link]][privload]
* [Electricity load forecasting under extreme heat and cold waves](#paper-esdf) (2026) [[link]][esdf] [[pdf]][esdf-pdf] [[code]][esdf-code]
* [Temporally-Conditioned Diffusion Transformer for appliance-level load synthesis in Non-Intrusive Load Monitoring](#paper-tcdit) (2026) [[link]][tcdit]
* [Coherent load profile synthesis with conditional diffusion for LV distribution network scenario generation](#paper-coherent) (2026) [[link]][coherent] [[pdf]][coherent-pdf] [[code]][coherent-code]
* [Generating Synthetic Net Load Data for Residential Customers With Physics-Informed Diffusion Models](#paper-netload) (2026) [[link]][netload]

### Vector-Quantized Variational Autoencoders (VQ-VAEs)

* [State-Transition-Constrained Generative Model for NILM Dataset Generation](#paper-stcvqvae) (2026) [[link]][stcvqvae]

### Flow Matching

* [Flow matching for synthetic data generation of residential building load and flexible devices](#paper-building-fm) (2026) [[link]][building-fm]
* [SmartMeterFM: Unifying Smart Meter Data Generative Tasks Using Flow Matching Models](#paper-smartmeterfm) (2026) [[link]][smartmeterfm] [[pdf]][smartmeterfm-pdf] [[code]][smartmeterfm-code]

### Hybrid Models

* [Smart Home Energy Management: VAE-GAN Synthetic Dataset Generator and Q-Learning](#paper-vaegan) (2024) [[link]][vaegan]

## Reviews

* <a name="paper-turowski"></a>Generating synthetic energy time series: A review [[link]][turowski]
    * M. Turowski, B. Heidrich, L. Weingärtner, L. Springer, K. Phipps, B. Schäfer, R. Mikut, V. Hagenmeyer. Renewable and Sustainable Energy Reviews, 2024.
* <a name="paper-zhang-review"></a>Deep generative models in energy system applications: Review, challenges, and future directions [[link]][zhang-review]
    * X. Zhang, A. Glaws, A. Cortiella, P. Emami, R. N. King. Applied Energy, 2025.

[Back to top](#awesome-generative-models-for-load-profile-synthesis)

[building-gan]: https://doi.org/10.1016/j.enbuild.2020.110299
[evgen]: https://arxiv.org/abs/2108.03762
[evgen-pdf]: https://arxiv.org/pdf/2108.03762
[copulas]: https://doi.org/10.1109/TSG.2021.3078394
[copulas-pdf]: https://pure.tudelft.nl/ws/portalfiles/portal/90363346/Conditional_Copula_Revised_Final.pdf
[cvae]: https://doi.org/10.1109/ISGT-Europe54678.2022.9960309
[cvae-pdf]: https://pure.tudelft.nl/ws/portalfiles/portal/139656882/Generating_Contextual_Load_Profiles_Using_a_Conditional_Variational_Autoencoder.pdf
[metadata]: https://doi.org/10.1016/j.enbuild.2024.114216
[metadata-code]: https://github.com/buds-lab/energy-diffusion
[multiload]: https://doi.org/10.1109/TSG.2023.3302192
[multiload-pdf]: https://arxiv.org/pdf/2210.01167
[multiload-code]: https://github.com/hughwln/MultiLoad-GAN_public
[rgan]: https://doi.org/10.1109/TIM.2024.3480225
[rgan-pdf]: https://arxiv.org/pdf/2410.15379
[xia]: https://doi.org/10.1016/j.segan.2024.101338
[xia-code]: https://github.com/xiaweijie1996/Generative-Models-for-Customer-Profile-Generation
[sociodiff]: https://doi.org/10.1109/TSG.2025.3575819
[sociodiff-code]: https://github.com/Intelligame/SocialDiff_code
[twin]: https://doi.org/10.1109/ICRERA66237.2025.11283760
[twin-pdf]: https://sparklab.engr.uky.edu/sites/spark/files/2026-01/ICRERA%202025%20Data%20Center%20Flexible%20Dispatch%20Digital%20Twin.pdf
[energydiff]: https://doi.org/10.1109/TSG.2025.3581472
[energydiff-pdf]: https://arxiv.org/pdf/2407.13538
[energydiff-code]: https://github.com/sentient-codebot/EnergyDiff-pub
[building-fm]: https://doi.org/10.1016/j.seta.2026.105599
[smartmeterfm]: https://arxiv.org/abs/2601.21706
[smartmeterfm-pdf]: https://arxiv.org/pdf/2601.21706
[smartmeterfm-code]: https://github.com/sentient-codebot/SmartMeterFM
[lsfe]: https://doi.org/10.1186/s42162-022-00214-7
[lsfe-pdf]: https://publikationen.bibliothek.kit.edu/1000150493/149271989
[shortage]: https://doi.org/10.1016/j.energy.2024.133640
[custom]: https://doi.org/10.1109/TSG.2024.3366212
[custom-pdf]: https://arxiv.org/pdf/2304.12076
[esdf]: https://doi.org/10.1038/s41467-026-77014-0
[esdf-pdf]: https://www.nature.com/articles/s41467-026-77014-0.pdf
[esdf-code]: https://github.com/hkuedl/Heat-Cold_Wave_Load_Forecasting
[labelfree]: https://doi.org/10.1016/j.apenergy.2026.128617
[tracegan]: https://doi.org/10.1109/TSG.2021.3078695
[tracegan-pdf]: https://makonin.com/doc/TSG_12%285%29.pdf
[tracegan-code]: https://github.com/smakonin/TraceGAN
[ctimegan]: https://doi.org/10.1109/TIM.2024.3381263
[robust-nilm]: https://doi.org/10.1016/j.energy.2025.135423
[stcvqvae]: https://doi.org/10.1109/TSG.2026.3763441
[tcdit]: https://doi.org/10.1016/j.energy.2026.142840
[multiscale]: https://doi.org/10.1016/j.apenergy.2024.122831
[diffcharge]: https://ieeexplore.ieee.org/document/10418170
[diffcharge-pdf]: https://arxiv.org/pdf/2308.09857
[diffcharge-code]: https://github.com/LSY-Cython/DiffCharge
[vaegan]: https://doi.org/10.1109/TSG.2023.3288824
[coherent]: https://doi.org/10.1016/j.segan.2026.102264
[coherent-pdf]: https://arxiv.org/pdf/2510.12832
[coherent-code]: https://github.com/strath-ai/lv-synthesis-diffusion
[netload]: https://doi.org/10.1109/TSG.2025.3625925
[dpwgan]: https://doi.org/10.1109/TSG.2022.3230671
[faraday]: https://arxiv.org/abs/2404.04314
[faraday-pdf]: https://arxiv.org/pdf/2404.04314
[faraday-code]: https://github.com/OpenSynth-energy/OpenSynth
[evaluation]: https://arxiv.org/abs/2407.11785
[evaluation-pdf]: https://arxiv.org/pdf/2407.11785
[turowski]: https://doi.org/10.1016/j.rser.2024.114842
[zhang-review]: https://doi.org/10.1016/j.apenergy.2024.125059
[privload]: https://doi.org/10.1109/TSG.2025.3608960
