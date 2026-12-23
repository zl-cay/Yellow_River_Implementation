# Yellow River Basin: reproducible inspection and preprocessing.
# Run this entire script in one Kaggle cell, or run with python --input FILE --output DIRECTORY.
# Dependencies: pandas, numpy, openpyxl, matplotlib (standard on Kaggle).
import argparse, json, os, re, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore', message='invalid value encountered in cast', category=RuntimeWarning)
MAPPING = {
  "全部农作物播种面积": "all_crop_sown_area",
  "其他夏杂粮播种面积": "other_summer_minor_grain_sown_area",
  "其他秋杂粮播种面积": "other_autumn_minor_grain_sown_area",
  "园林水果产量": "orchard_fruit_production",
  "夏粮产量": "summer_grain_production",
  "夏粮播种面积": "summer_grain_sown_area",
  "大豆产量": "soybean_production",
  "大豆播种面积": "soybean_sown_area",
  "小麦产量": "wheat_production",
  "小麦播种面积": "wheat_sown_area",
  "当年机械播种面积": "mechanical_sown_area",
  "棉花产量": "cotton_production",
  "棉花播种面积": "cotton_sown_area",
  "油料产量": "oilseed_production",
  "油料播种面积": "oilseed_sown_area",
  "油菜籽播种面积": "rapeseed_sown_area",
  "烤烟播种面积": "flue_cured_tobacco_sown_area",
  "燕麦产量": "oat_production",
  "燕麦播种面积": "oat_sown_area",
  "猪肉产量": "pork_production",
  "玉米产量": "maize_production",
  "玉米播种面积": "maize_sown_area",
  "瓜果类产量": "melon_fruit_production",
  "瓜果类播种面积": "melon_fruit_sown_area",
  "禽蛋产量": "egg_production",
  "秋粮产量": "autumn_grain_production",
  "秋粮播种面积": "autumn_grain_sown_area",
  "稻谷产量": "paddy_rice_production",
  "粮食作物受灾面积_粮食作物_全部自然灾害": "grain_disaster_affected_area",
  "粮食作物绝收面积_粮食作物_全部自然灾害": "grain_total_crop_failure_area",
  "粮食总产量": "grain_total_production",
  "粮食播种面积": "grain_sown_area",
  "粮食播种面积占总播种面积比重": "grain_share_of_total_sown_area",
  "荞麦产量": "buckwheat_production",
  "荞麦播种面积": "buckwheat_sown_area",
  "蔬菜产量": "vegetable_production",
  "蔬菜及食用菌产量": "vegetable_edible_fungi_production",
  "蔬菜及食用菌播种面积": "vegetable_edible_fungi_sown_area",
  "薯类产量": "tuber_production",
  "薯类播种面积": "tuber_sown_area",
  "谷子产量": "millet_production",
  "谷子播种面积": "millet_sown_area",
  "谷物产量": "cereal_production",
  "谷物播种面积": "cereal_sown_area",
  "豆类产量": "pulse_production",
  "豆类播种面积": "pulse_sown_area",
  "马铃薯产量": "potato_production",
  "马铃薯播种面积": "potato_sown_area",
  "高粱产量": "sorghum_production",
  "高粱播种面积": "sorghum_sown_area",
  "鲜薯马铃薯产量": "fresh_tuber_potato_production",
  "麻类播种面积": "fiber_crop_sown_area",
  "TCI_原产品年度县均值": "tci_annual",
  "TVDI_原产品年度县均值": "tvdi_annual",
  "TerraClimate_aet_年总毫米": "terraclimate_aet_mm",
  "TerraClimate_def_年总毫米": "terraclimate_def_mm",
  "TerraClimate_pet_年总毫米": "terraclimate_pet_mm",
  "TerraClimate_soil_年均毫米": "terraclimate_soil_mm",
  "TerraClimate_vpd_年均千帕": "terraclimate_vpd_kpa",
  "VCI_原产品年度县均值": "vci_annual",
  "VHI_原产品年度县均值": "vhi_annual",
  "CDIA_灌溉面积_公顷": "cdia_irrigated_area_ha",
  "CIrrMap250_灌溉面积_公顷": "cirrmap250_irrigated_area_ha",
  "有效灌溉面积": "effective_irrigated_area",
  "有效灌溉面积_官方原表公顷": "effective_irrigated_area_official_ha",
  "节水灌溉类机械套数": "water_saving_irrigation_equipment_sets",
  "GDP": "gdp",
  "GDP指数": "gdp_index",
  "一般公共预算支出": "public_budget_expenditure",
  "一般公共预算收入": "public_budget_revenue",
  "乡村人口": "rural_population",
  "乡村人口数": "rural_population_count",
  "乡村从业人员": "rural_employment",
  "乡村从业人员数": "rural_employment_count",
  "乡村其他行业从业人员数": "rural_other_industry_employment",
  "乡村农林牧渔业从业人员": "rural_agriculture_forestry_livestock_fishery_employment",
  "乡村劳动力资源数": "rural_labor_resources",
  "乡村及村以下办水电站个数": "rural_hydropower_station_count",
  "乡村及村以下办水电站装机容量": "rural_hydropower_installed_capacity",
  "乡村女性人口数": "rural_female_population",
  "乡村女性从业人员数": "rural_female_employment_count",
  "乡村女性农业从业人员数": "rural_female_agricultural_employment",
  "乡村女性劳动力资源数": "rural_female_labor_resources",
  "乡村工业从业人员数": "rural_industrial_employment",
  "乡村建筑业从业人员数": "rural_construction_employment",
  "乡村户数": "rural_household_count",
  "乡村男性人口数": "rural_male_population",
  "乡村男性从业人员数": "rural_male_employment",
  "乡村男性农业从业人员数": "rural_male_agricultural_employment",
  "乡村男性劳动力资源数": "rural_male_labor_resources",
  "乡镇个数": "township_count",
  "乡镇政府个数": "township_government_count",
  "人口出生率": "birth_rate",
  "人口死亡率": "death_rate",
  "人口自然增长率": "natural_population_growth_rate",
  "人均GDP": "gdp_per_capita",
  "人均GDP指数": "gdp_per_capita_index",
  "人均地区生产总值": "regional_gdp_per_capita",
  "农业机械总动力": "agricultural_machinery_total_power",
  "农作物受灾面积_全部农作物_全部自然灾害": "all_crop_disaster_affected_area",
  "农作物成灾面积_全部农作物_全部自然灾害": "all_crop_disaster_damage_area",
  "农作物绝收面积_全部农作物_全部自然灾害": "all_crop_total_failure_area",
  "农村居民人均可支配收入": "rural_disposable_income_per_capita",
  "农村居民人均纯收入": "rural_net_income_per_capita",
  "农林水事务支出": "agriculture_forestry_water_expenditure",
  "农林牧渔业总产值": "agriculture_forestry_livestock_fishery_output",
  "农林牧渔及服务业总产值": "agriculture_forestry_livestock_fishery_services_output",
  "农用塑料薄膜使用量": "agricultural_plastic_film_use",
  "农用排灌动力机械台数": "agricultural_drainage_irrigation_power_machines",
  "农用排灌柴油机台数": "agricultural_drainage_irrigation_diesel_engines",
  "农用排灌电动机台数": "agricultural_drainage_irrigation_electric_motors",
  "农用柴油使用量": "agricultural_diesel_use",
  "农用水泵台数": "agricultural_water_pumps",
  "农用运输车数": "agricultural_transport_vehicle_count",
  "农用运输车辆数": "agricultural_transport_vehicles",
  "化肥实物量": "fertilizer_physical_quantity",
  "化肥施用实物量": "fertilizer_applied_physical_quantity",
  "国家基建占用耕地面积": "cultivated_land_occupied_by_state_construction",
  "地区生产总值": "regional_gdp",
  "地膜使用量": "mulching_film_use",
  "城镇化率": "urbanization_rate",
  "城镇单位就业人员平均工资": "urban_unit_employee_average_wage",
  "城镇单位年末就业人员": "urban_unit_year_end_employment",
  "城镇居民人均可支配收入": "urban_disposable_income_per_capita",
  "城镇常住人口": "urban_resident_population",
  "城镇户籍人口": "urban_registered_population",
  "复合肥实物量": "compound_fertilizer_physical_quantity",
  "复合肥折纯量": "compound_fertilizer_nutrient_quantity",
  "大中型农用拖拉机台数": "large_medium_agricultural_tractors",
  "大中型拖拉机台数": "large_medium_tractors",
  "女性乡村从业人员": "female_rural_employment",
  "女性常住人口": "female_resident_population",
  "小型农用拖拉机台数": "small_agricultural_tractors",
  "小型拖拉机台数": "small_tractors",
  "居民人均可支配收入": "disposable_income_per_capita",
  "常住人口": "resident_population",
  "常住人口性别比": "resident_sex_ratio",
  "年末常住人口": "year_end_resident_population",
  "年末常用耕地面积": "year_end_regular_cultivated_area",
  "年末牛存栏量": "year_end_cattle_inventory",
  "年末生猪存栏量": "year_end_pig_inventory",
  "年末羊存栏量": "year_end_sheep_inventory",
  "当年减少耕地面积": "cultivated_area_decrease",
  "当年增加耕地面积": "cultivated_area_increase",
  "当年实际机耕地面积": "actual_mechanically_tilled_area",
  "当年机械收获面积": "mechanically_harvested_area",
  "当年机械耕地面积": "mechanically_tilled_area",
  "户籍人口": "registered_population",
  "户籍女性人口": "registered_female_population",
  "户籍户数": "registered_households",
  "户籍男性人口": "registered_male_population",
  "拖拉机配套农具台数": "tractor_implements",
  "新开荒地面积": "newly_reclaimed_area",
  "旱地面积": "dryland_area",
  "机动脱粒机台数": "motorized_threshers",
  "村委会个数": "village_committee_count",
  "村民委员会个数": "villagers_committee_count",
  "氮肥实物量": "nitrogen_fertilizer_physical_quantity",
  "氮肥折纯量": "nitrogen_fertilizer_nutrient_quantity",
  "水田面积": "paddy_field_area",
  "灌溉机电井数": "motorized_irrigation_wells",
  "灾害防治及应急管理支出": "disaster_prevention_emergency_management_expenditure",
  "牛出栏量": "cattle_slaughter_count",
  "生猪出栏量": "pig_slaughter_count",
  "男性常住人口": "male_resident_population",
  "磷肥实物量": "phosphate_fertilizer_physical_quantity",
  "磷肥折纯量": "phosphate_fertilizer_nutrient_quantity",
  "社会消费品零售总额": "retail_sales_consumer_goods",
  "第一产业增加值": "primary_industry_value_added",
  "第一产业增加值指数": "primary_industry_value_added_index",
  "第三产业增加值": "tertiary_industry_value_added",
  "第三产业增加值指数": "tertiary_industry_value_added_index",
  "第二产业增加值": "secondary_industry_value_added",
  "第二产业增加值指数": "secondary_industry_value_added_index",
  "羊出栏量": "sheep_slaughter_count",
  "联合收割机台数": "combine_harvester_count",
  "财政教育支出": "public_education_expenditure",
  "迁入人口": "in_migration",
  "迁出人口": "out_migration",
  "退耕改果茶桑面积": "cropland_converted_to_fruit_tea_mulberry",
  "退耕造林面积": "cropland_converted_to_forest",
  "金融机构存款余额": "financial_institution_deposits",
  "金融机构贷款余额": "financial_institution_loans",
  "钾肥实物量": "potash_fertilizer_physical_quantity",
  "钾肥折纯量": "potash_fertilizer_nutrient_quantity",
  "镇政府个数": "town_government_count",
  "化肥施用量（折纯）": "fertilizer_applied_nutrient_quantity",
  "农药使用量": "pesticide_use",
  "化肥施用量(实物量)": "fertilizer_application_physical_quantity"
}
IDENT = {'省份':'province','地市或地区':'prefecture','县名':'county_name','2024县代码':'county_code','研究区':'research_zone','年份':'year'}
KEY = ['county_code','year']
CROPS = {'grain':('grain_total_production','grain_sown_area'), 'wheat':('wheat_production','wheat_sown_area'), 'maize':('maize_production','maize_sown_area'), 'cereal':('cereal_production','cereal_sown_area')}
CLIMATE = ['terraclimate_aet_mm','terraclimate_def_mm','terraclimate_pet_mm','terraclimate_soil_mm','terraclimate_vpd_kpa']
VEG = ['tci_annual','tvdi_annual','vci_annual','vhi_annual']
IRR = ['cdia_irrigated_area_ha','cirrmap250_irrigated_area_ha']
INPUTS = ['fertilizer_applied_nutrient_quantity','pesticide_use','effective_irrigated_area','effective_irrigated_area_official_ha','regional_gdp_per_capita']
UNIT_EN = {'公顷':'ha','亩':'mu','万亩':'10000 mu','千公顷':'1000 ha','吨':'t','万吨':'10000 t','亿元':'100 million CNY','万元':'10000 CNY','元':'CNY','元/人':'CNY/person','人':'person','万人':'10000 persons','户':'household','万户':'10000 households','千瓦':'kW','台':'units','套':'sets','个':'count','辆':'vehicles','眼':'wells','万头':'10000 head','万只':'10000 animals','%':'%','‰':'per mille','女=100':'female=100','见原产品或来源文件':'see original product/source'}
PROVINCES={'山西省':'Shanxi','陕西省':'Shaanxi','河南省':'Henan'}
PREFECTURES={'晋中市':'Jinzhong','运城市':'Yuncheng','临汾市':'Linfen','吕梁市':'Luliang','洛阳市':'Luoyang','三门峡市':'Sanmenxia','西安市':'Xi an','铜川市':'Tongchuan','宝鸡市':'Baoji','咸阳市':'Xianyang','渭南市':'Weinan'}

def find_input():
    roots=[Path('/kaggle/input'),Path('/mnt/data'),Path.cwd()]
    for root in roots:
        if root.exists():
            hits=sorted(root.rglob('*.xlsx')) if str(root)=='/kaggle/input' else sorted(root.glob('*.xlsx'))
            for path in hits:
                if '黄河流域128县' in path.name: return path
            # Accept a renamed file only after checking the workbook schema.
            for path in hits:
                try:
                    with pd.ExcelFile(path) as x:
                        if '01_县年综合总表' in x.sheet_names: return path
                except Exception: pass
    raise FileNotFoundError('Upload the Yellow River XLSX, or specify --input.')

def main(path, out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    def save(df,name): df.to_csv(out/name,index=False,encoding='utf-8-sig')
    print('Reading workbook:',path,flush=True)
    with pd.ExcelFile(path,engine='openpyxl') as x:
        # Read every sheet, but do not use candidate values as verified observations.
        sheets={}
        for name in x.sheet_names:
            h=pd.read_excel(x,sheet_name=name,nrows=0).columns
            codecols=[k for k in h if k in ['2024县代码','县代码','gbcounty','原始县代码','拟匹配的2024县代码']]
            sheets[name]=pd.read_excel(x,sheet_name=name,dtype={k:str for k in codecols})
            print(' ',name,sheets[name].shape,flush=True)
    def sheet(prefix): return next(v.copy() for k,v in sheets.items() if k.startswith(prefix))
    raw=sheet('01_'); dic=sheet('07_'); source=sheet('13_'); coverage=sheet('08_'); audit=sheet('单位核对记录'); unresolved=sheet('未合并数据及原因'); monthly=sheet('02_'); static=sheet('04_'); hh=sheet('03_')
    assert set(raw.columns)==set(IDENT)|set(MAPPING), 'Workbook differs from the audited 195-column schema.'
    assert set(dic['变量列'])==set(MAPPING), 'Dictionary differs from expected schema.'
    annual=raw.rename(columns=IDENT|MAPPING); features=list(MAPPING.values()); n=len(annual)
    assert not annual.duplicated(KEY).any() and not annual[KEY].isna().any().any(), 'Invalid county-year keys.'
    assert annual['county_code'].str.fullmatch(r'\d{6}').all()
    expected=pd.MultiIndex.from_product([annual.county_code.unique(),range(2000,2025)],names=KEY)
    assert set(pd.MultiIndex.from_frame(annual[KEY]))==set(expected), 'Unexpected panel structure.'
    for col in features: annual[col]=pd.to_numeric(annual[col],errors='raise')
    clean=annual.copy(); clean['province_en']=clean.province.map(PROVINCES);clean['prefecture_en']=clean.prefecture.map(PREFECTURES);clean['research_zone_en']=clean.research_zone.map({'核心区':'core','扩展区':'extended'})
    save(pd.DataFrame([{'worksheet':k,'rows':len(v),'columns':len(v.columns),'nonempty_cells':int(v.notna().sum().sum())} for k,v in sheets.items()]),'dataset_summary.csv')
    # Preserve dictionary units; no blanket conversion or second application of audited conversions.
    dictionary=dic.rename(columns={'变量列':'original_chinese','五类':'category_original','含义与口径':'definition_original','单位':'unit_original','实际最早年份':'first_year','实际最晚年份':'last_year','实际有值年份数':'observed_years','覆盖县数':'observed_counties','已核验或产品QA县年':'documented_nonmissing'})
    dictionary['variable_en']=dictionary.original_chinese.map(MAPPING);dictionary['unit_en']=dictionary.unit_original.map(UNIT_EN).fillna(dictionary.unit_original)
    dictionary['category_en']=dictionary.category_original.str[0].map({'A':'agricultural production','B':'climate shocks','C':'policy and irrigation','D':'agricultural inputs and controls'})
    dictionary['observed_nonmissing']=dictionary.variable_en.map(annual[features].count()); dictionary['coverage_matches_workbook']=dictionary.observed_nonmissing==dictionary.documented_nonmissing
    save(dictionary,'variable_dictionary.csv')
    # Formal value provenance and unresolved unit/source checks.
    obs=raw.melt(id_vars=['2024县代码','年份'],value_vars=list(MAPPING),var_name='指标',value_name='main_value').dropna().rename(columns={'2024县代码':'县代码'})
    s=source.merge(obs,on=['县代码','年份','指标'],how='left',validate='one_to_one').merge(dic[['变量列','单位']].rename(columns={'单位':'dictionary_unit'}),left_on='指标',right_on='变量列',how='left',validate='many_to_one')
    s['effective_source_unit']=s['核对后单位'].fillna(s['单位']);s['effective_source_value']=pd.to_numeric(s['核对后数值'].fillna(s['原值']),errors='coerce')
    s['source_value_matches_main']=np.isclose(s.effective_source_value,s.main_value,rtol=1e-8,atol=1e-8,equal_nan=False)
    s['unit_matches_dictionary']=s.effective_source_unit==s.dictionary_unit
    status=s['本轮单位核验状态'].fillna(''); confirmed='原表指标县年单位逐格确认，可按规则修正'
    s['unresolved_verification']=status.ne('')&status.ne(confirmed)
    s['exclude_from_analysis']=s.unresolved_verification|~s.source_value_matches_main|~s.unit_matches_dictionary
    s['variable_en']=s['指标'].map(MAPPING)
    save(s,'unit_validation_report.csv');save(audit,'original_unit_audit.csv')
    bad=s.loc[s.exclude_from_analysis,['县代码','年份','指标','variable_en','main_value','本轮单位核验状态','unit_matches_dictionary','source_value_matches_main']].copy()
    # Only exclude flagged populated cells; never modify the original raw data.
    clean=clean.set_index(KEY)
    for v,grp in bad.groupby('variable_en'):
        valid=[(c,y) for c,y in zip(grp['县代码'],grp['年份']) if (c,y) in clean.index]
        if valid: clean.loc[valid,v]=np.nan
    clean=clean.reset_index()
    save(bad,'excluded_source_cells.csv');save(unresolved,'unmerged_candidate_records.csv');save(sheet('未合并数据说明'),'unmerged_reason_summary.csv')
    # Compare unresolved candidates against main keys. Candidate conflicts are flagged, not merged or used as replacements.
    cand=unresolved.rename(columns={'拟匹配的2024县代码':'county_code','年份':'year','对应标准变量名称':'variable_cn'})
    cand['variable_en']=cand.variable_cn.map(MAPPING)
    candkeys=cand.dropna(subset=KEY+['variable_en']).drop_duplicates(KEY+['variable_en'])[KEY+['variable_en']]
    annual_long=annual.melt(id_vars=KEY,value_vars=features,var_name='variable_en',value_name='value').dropna()
    overlap=candkeys.merge(annual_long,on=KEY+['variable_en'],how='inner');save(overlap,'candidate_overlap_with_existing_values.csv')
    # Record original availability vs strict analysis availability, plus counts documented in sheet 08.
    miss=pd.DataFrame({'variable_en':features,'original_nonmissing':annual[features].count().reindex(features).values,'analysis_nonmissing':clean[features].count().reindex(features).values})
    miss['original_missing']=n-miss.original_nonmissing;miss['analysis_missing']=n-miss.analysis_nonmissing;miss['original_coverage_pct']=100*miss.original_nonmissing/n;miss['analysis_coverage_pct']=100*miss.analysis_nonmissing/n
    miss=miss.merge(dictionary[['variable_en','original_chinese','category_en','unit_original']],on='variable_en',validate='one_to_one');save(miss.sort_values('analysis_nonmissing',ascending=False),'missing_value_report.csv');save(coverage,'documented_indicator_coverage.csv')
    # Yield QC: only production in tonnes and sown area in hectares are eligible.
    # 20 t/ha is an analyst-chosen screening threshold, not an externally validated biological limit.
    targets=[]; outliers=[]; av=[]
    for crop,(prod,area) in CROPS.items():
        unit_by_name=dictionary.set_index('variable_en').unit_original
        assert unit_by_name[prod]=='吨' and unit_by_name[area]=='公顷', f'Unexpected units for {crop}'
        p,a=annual[prod],annual[area]; paired=p.notna()&a.notna(); raw_y=p/a.where(a>0); p2,a2=clean[prod],clean[area]; y=p2/a2.where(a2>0)
        q=np.select([~paired,paired&(p.lt(0)|a.le(0)),paired&(p2.isna()|a2.isna()),y.gt(20)],['missing_input','invalid_sign_or_area','unresolved_source_check','above_20_t_ha'],default='retained')
        col=f'{crop}_yield_t_ha';clean[col]=y.where(q=='retained')
        tmp=annual[KEY+['county_name','province']].copy();tmp['crop']=crop;tmp['production_raw_t']=p;tmp['area_raw_ha']=a;tmp['raw_ratio_t_ha']=raw_y;tmp['qc_status']=q;tmp['analysis_yield_t_ha']=clean[col];tmp['low_yield_review_flag']=clean[col].lt(0.1)&clean[col].notna();targets.append(tmp)
        outliers.append(tmp.loc[(tmp.qc_status!='retained')&(tmp.qc_status!='missing_input')|tmp.low_yield_review_flag].copy())
        valid=clean[col].notna();av.append({'crop':crop,'production_nonmissing':int(p.notna().sum()),'area_nonmissing':int(a.notna().sum()),'paired_nonmissing':int(paired.sum()),'raw_positive_area_ratio':int(raw_y.notna().sum()),'unresolved_source_exclusions':int((q=='unresolved_source_check').sum()),'above_20_exclusions':int((q=='above_20_t_ha').sum()),'invalid_sign_or_area':int((q=='invalid_sign_or_area').sum()),'retained_yields':int(valid.sum()),'retained_counties':int(clean.loc[valid,'county_code'].nunique()),'retained_2003_2020':int((valid&clean.year.between(2003,2020)).sum())})
    target_cols=[f'{c}_yield_t_ha' for c in CROPS]; target_long=pd.concat(targets,ignore_index=True);save(target_long,'target_quality_audit.csv');save(pd.concat(outliers,ignore_index=True),'outlier_report.csv');save(pd.DataFrame(av),'target_availability.csv')
    # Calendar-based monthly summaries. Compute only complete 3- or 12-month windows.
    # These are descriptive features, not established crop-specific growing seasons.
    month=monthly.rename(columns={'县代码':'county_code','年份':'year','月份':'month','尺度':'scale','SPEI县域均值':'spei','月平均气温_原单位':'temperature_original_unit'})
    month['scale']=month.scale.astype(str);assert month.month.between(1,12).all() and not month.duplicated(KEY+['month','scale']).any()
    month['series']=month.scale.map({'3':'spei3','6':'spei6','逐月平均气温':'temperature'});assert month.series.notna().all()
    month['value']=month.spei.where(month.series!='temperature',month.temperature_original_unit)
    save(month.groupby('series').agg(rows=('value','size'),observed_values=('value','count'),first_year=('year','min'),last_year=('year','max'),counties=('county_code','nunique')).reset_index(),'monthly_climate_coverage.csv')
    monthly_features=clean[KEY].copy();climcols=[]
    for series in ['temperature','spei3','spei6']:
        for label,months in [('annual',range(1,13)),('q1',range(1,4)),('q2',range(4,7)),('q3',range(7,10)),('q4',range(10,13))]:
            subset=month.loc[(month.series==series)&month.month.isin(months)].copy();g=subset.groupby(KEY).value.agg(['count','mean','min','max']);g.loc[g['count']!=len(months),['mean','min','max']]=np.nan
            if series!='temperature':
                g['dry_months_le_minus1']=subset.assign(dry=np.where(subset.value.notna(),subset.value.le(-1).astype(float),np.nan)).groupby(KEY).dry.sum(min_count=len(months))
            g=g.rename(columns={v:f'{series}_{label}_{v}' for v in g.columns});climcols.extend([c for c in g if not c.endswith('_count')]);monthly_features=monthly_features.merge(g.reset_index(),on=KEY,how='left',validate='one_to_one')
    save(monthly_features,'annual_climate_features.csv')
    # Static GIS data: retain original source units; do not assume topography definition or observation vintage.
    st=static.rename(columns={'2024县代码':'county_code','省份':'static_province','地形起伏度_原表口径待核':'terrain_relief_unverified','河网有交集_GIS原提取':'gis_river_intersection','GDW水库面有交集_GIS原提取':'gis_reservoir_intersection','GDW大坝点有交集_GIS原提取':'gis_dam_intersection','任一已得湖库或坝点有交集_GIS原提取':'gis_any_reservoir_or_dam_intersection'});assert not st.duplicated('county_code').any()
    soil=[v for v in st if v.startswith('SoilGrids_')];gis=[v for v in st if v.startswith('gis_')]
    for v in gis: st[v]=st[v].astype(str).str.lower().map({'true':1,'false':0,'1':1,'0':0})
    save(st,'static_county_attributes.csv');save(pd.DataFrame({'variable':soil+gis+['terrain_relief_unverified'],'unit_or_definition':['original product unit; verify metadata']*len(soil)+['binary intersection, not infrastructure intensity']*len(gis)+['original definition unresolved; excluded from modeling feature list']}),'static_variable_notes.csv')
    # Household level is not merged into county panel. Candidate household measures remain unverified.
    save(pd.DataFrame([{'records':len(hh),'counties':hh.gbcounty.nunique(),'unique_anonymous_ids':hh['匿名户标识'].nunique(),'first_year':pd.to_numeric(hh.year).min(),'last_year':pd.to_numeric(hh.year).max(),'household_year_duplicate_rows':int(hh.duplicated(['gbcounty','year','匿名户标识']).sum())}]),'household_coverage_summary.csv')
    integrated=clean.merge(monthly_features,on=KEY,how='left',validate='one_to_one').merge(st.drop(columns='static_province'),on='county_code',how='left',validate='many_to_one').sort_values(KEY)
    assert len(integrated)==n and not integrated.duplicated(KEY).any()
    save(integrated,'integrated_dataset.csv')
    # Modeling subset excludes same-year target components, all other crop outputs and area,
    # and terrain relief with unresolved definition. No imputation/scaling before a split.
    env=CLIMATE+VEG+IRR+INPUTS+climcols+soil+gis
    env=list(dict.fromkeys(env)); ids=KEY+['province_en','prefecture_en','county_name','research_zone_en']
    retro=integrated[ids+target_cols+env].copy();save(retro,'retrospective_modeling_dataset.csv')
    # Strict previous-calendar-year join, not shift across gaps. Static predictors are excluded from forecast
    # input because their measurement vintage is not established by this workbook.
    lag_columns=CLIMATE+VEG+IRR+INPUTS+climcols+target_cols
    lag=integrated[KEY+lag_columns].copy();lag['year']+=1;lag=lag.rename(columns={v:v+'_lag1' for v in lag_columns});forecast=integrated[ids+target_cols].merge(lag,on=KEY,how='left',validate='one_to_one');save(forecast,'lagged_forecasting_dataset.csv')
    joint=[]
    for start,end in [(2000,2024),(2003,2020),(2003,2022),(2015,2020),(2021,2024)]:
        sub=integrated[integrated.year.between(start,end)]
        for t in target_cols:
            for tag,req in [('target_only',[]),('climate_core',CLIMATE+['temperature_annual_mean','spei3_annual_mean','spei6_annual_mean']),('climate_plus_vegetation_irrigation',CLIMATE+['temperature_annual_mean','spei3_annual_mean','spei6_annual_mean']+VEG+IRR),('climate_plus_vegetation_irrigation_and_inputs',CLIMATE+['temperature_annual_mean','spei3_annual_mean','spei6_annual_mean']+VEG+IRR+INPUTS[:2])]:
                ok=sub[[t]+req].notna().all(axis=1);joint.append({'start_year':start,'end_year':end,'target':t,'feature_set':tag,'records':int(ok.sum()),'counties':int(sub.loc[ok,'county_code'].nunique()),'years':int(sub.loc[ok,'year'].nunique())})
    joint=pd.DataFrame(joint);save(joint,'joint_feature_target_coverage.csv')
    county=integrated[ids+target_cols].copy();county['annual_features_present']=integrated[features].notna().sum(axis=1);save(county,'county_year_coverage.csv')
    yearly=integrated.groupby('year')[target_cols].agg(['count','median','mean']);yearly.columns=['_'.join(v) for v in yearly.columns];save(yearly.reset_index(),'yearly_target_summary.csv')
    regional=integrated.groupby('province_en')[target_cols].agg(['count','median','mean']);regional.columns=['_'.join(v) for v in regional.columns];save(regional.reset_index(),'regional_target_summary.csv')
    desc=retro[target_cols+CLIMATE+VEG+IRR+INPUTS].describe().T.reset_index().rename(columns={'index':'variable'});save(desc,'descriptive_statistics.csv')
    corr=retro[target_cols+CLIMATE+VEG+IRR+INPUTS].corr(method='spearman',min_periods=30);corr.rename_axis('variable').reset_index().to_csv(out/'exploratory_spearman_correlations.csv',index=False,encoding='utf-8-sig')
    # Pairwise sample counts are essential for sparse data.
    vv=retro[target_cols+CLIMATE+VEG+IRR+INPUTS].notna().astype(int);(vv.T@vv).rename_axis('variable').reset_index().to_csv(out/'correlation_pair_counts.csv',index=False,encoding='utf-8-sig')
    # Exploratory plots, not model results. Medians describe available county-year records only.
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
    top=miss.sort_values('analysis_coverage_pct').tail(20);fig,ax=plt.subplots(figsize=(8,6));ax.barh(top.variable_en,top.analysis_coverage_pct);ax.set(xlabel='Available county-year observations (%)',xlim=(0,100),title='Annual indicator coverage after source screening');fig.tight_layout();fig.savefig(out/'figure_01_indicator_coverage.png',dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5));
    for t in target_cols[:3]: ax.plot(yearly.index,yearly[t+'_count'],marker='o',ms=3,label=t.split('_')[0].title())
    ax.set(xlabel='Year',ylabel='Retained county-year observations',title='Temporal availability of quality-screened crop yields');ax.legend();fig.tight_layout();fig.savefig(out/'figure_02_yield_coverage.png',dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5));
    for t in target_cols[:3]: ax.plot(yearly.index,yearly[t+'_median'],marker='o',ms=3,label=t.split('_')[0].title())
    ax.set(xlabel='Year',ylabel='Median yield (t/ha)',title='Median yield among available county records');ax.legend();fig.tight_layout();fig.savefig(out/'figure_03_median_yield.png',dpi=300);plt.close(fig)
    report={'source_workbook':Path(path).name,'source_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'worksheets':len(sheets),'county_year_rows':n,'county_count':int(annual.county_code.nunique()),'prefecture_count':int(annual.prefecture.nunique()),'years':[int(annual.year.min()),int(annual.year.max())],'annual_variables':len(features),'raw_annual_nonmissing':int(annual[features].count().sum()),'raw_annual_missing':int(annual[features].isna().sum().sum()),'analysis_annual_nonmissing':int(clean[features].count().sum()),'excluded_source_cells':int(len(bad)),'unresolved_source_status_rows':int(s.unresolved_verification.sum()),'unit_mismatch_rows':int((~s.unit_matches_dictionary).sum()),'source_value_mismatch_rows':int((~s.source_value_matches_main).sum()),'unmerged_candidate_records':len(unresolved),'candidate_overlap_with_existing_values':len(overlap),'monthly_rows':len(month),'static_counties':len(st),'household_rows':len(hh),'integrated_columns':len(integrated.columns),'retrospective_columns':len(retro.columns),'forecast_columns':len(forecast.columns),'targets':av,'dictionary_count_mismatches':int((~dictionary.coverage_matches_workbook).sum()),'assumptions':['No external source verification performed.','Existing verified/main-table observations retained unless source ledger flags unresolved status, unit mismatch or value discrepancy. Candidate records are excluded from feature construction.','Original units preserved; no automatic conversion from a candidate factor.','Yield screening uses positive area, nonnegative production, and a provisional upper bound of 20 t/ha; low yields below 0.1 t/ha flagged, not removed.','Monthly aggregations require complete calendar windows; SPEI drought month threshold -1 is an exploratory convention.','Contemporaneous dataset is retrospective, not pre-season forecasting. Lagged dataset uses prior calendar year; actual historical publication dates and product vintage still need confirmation.','No imputations, scaling, fitted model or train/test split performed. Any later imputation or feature selection must be fitted on training data only.','Static soil/GIS values linked to county, not interpreted as annual measurements. Soil product units and vintage need verification; terrain definition is unresolved.','Correlation is descriptive, not causal.']}
    (out/'preprocessing_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['assumptions','targets']},indent=2,ensure_ascii=False));print(pd.DataFrame(av).to_string(index=False));print('\n2003-2020 joint coverage:\n',joint.query('start_year==2003 and end_year==2020').to_string(index=False)); print('OUTPUT:',out,flush=True)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path);parser.add_argument('--output',type=Path);args,_=parser.parse_known_args();path=args.input or find_input();output=args.output or Path('/kaggle/working/yellow_river_preprocessing' if Path('/kaggle/working').exists() else './yellow_river_preprocessing');main(path,output)
